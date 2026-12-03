"""CUDA source of the segment rasterizer (forward and backward).

The per-pixel optical depth follows render.wgsl of the official WebGPU viewer
(site/scenes/gpu2/shaders/render.wgsl), including its tanh-based erf approximation, so a
released model renders the same way here. The backward kernel is a hand-written adjoint of
the same expressions; tests/test_raster.py checks it against float64 autograd.

Per-primitive record, 16 floats:
  0 ax, 1 ay   screen position of endpoint a (pixel centres at integers)
  2 dx, 3 dy   screen vector a -> b
  4 s11, 5 s12, 6 s22   projected kernel "covariance" at the midpoint, without the 2D filter.
                        Convention: kernel = exp(-x^T M^-1 x), i.e. M is twice a covariance.
  7 ga, 8 gb   z_mid / z_a and z_mid / z_b (inverse-depth scale of the kernel at each end)
  9 K          density * 0.5*s0*(s1+s2) * |Jx x Jy|
  10 L         Mahalanobis length of the screen segment under the unfiltered kernel
  11 cut       truncation radius (squared Mahalanobis), no gradient
  12..14 rgb
  15 flag      1 = point-like path (segment much shorter than its kernel), no gradient
"""

SRC = r"""
#define K_ERF 2.2567583f
#define C_ERF 0.08945f
#define SQRT_PI 1.7724538509055159f
#define HSPI 0.88622692545275801f
#define ALPHA_MAX 0.9999f
#define T_MIN 1e-4f
#define NP 16

__device__ __forceinline__ float sigk(float t) {
    float z = t * (1.f + C_ERF * t * t);
    return 1.f / (1.f + expf(-K_ERF * z));
}

// Amplitude normalisation N(L, g) = L g / (sqrt(pi) erf(L / 2g)) and its partials.
__device__ __forceinline__ float ampN(float L, float g, float &dNdL, float &dNdg) {
    if (L < 0.1f * g) {
        float gv = g * g, q = gv - L * L / 12.f;
        dNdL = gv * gv * (L / 6.f) / (q * q);
        dNdg = (4.f * g * gv * q - 2.f * gv * gv * g) / (q * q);
        return gv * gv / q;
    }
    float x = 0.5f * L / g;
    if (2.f * x < 12.f) {
        float t = expf(-K_ERF * x * (1.f + C_ERF * x * x));
        float omt = 1.f - t;
        float R = (1.f + t) / omt;
        float dRdx = -2.f * t * K_ERF * (1.f + 3.f * C_ERF * x * x) / (omt * omt);
        float c = L * g / SQRT_PI;
        dNdL = g / SQRT_PI * R + c * dRdx * (0.5f / g);
        dNdg = L / SQRT_PI * R - c * dRdx * (x / g);
        return c * R;
    }
    dNdL = g / SQRT_PI;
    dNdg = L / SQRT_PI;
    return L * g / SQRT_PI;
}

// Optical depth of one primitive at pixel (X, Y). Returns false when truncated.
__device__ __forceinline__ bool tau_fwd(const float *P, float X, float Y, float f, float &tau) {
    float dx = P[2], dy = P[3], s11 = P[4], s12 = P[5], s22 = P[6], ga = P[7], gb = P[8], cut = P[11];
    float px = X - P[0], py = Y - P[1];
    float det = fmaxf(s11 * s22 - s12 * s12, 0.f), tr = s11 + s22;
    float q1 = s22 * dx - s12 * dy, q2 = s11 * dy - s12 * dx;
    float ah = fmaxf(dx * q1 + dy * q2, 0.f), af = dx * dx + dy * dy;
    float g, opl;
    if (P[15] > 0.5f) {
        g = 0.5f * (ga + gb);
        float gg = g * g;
        float Dl = gg * (gg * det + f * tr) + f * f;
        float kx = px - 0.5f * dx, ky = py - 0.5f * dy;
        float m1 = s22 * kx - s12 * ky, m2 = s11 * ky - s12 * kx;
        float ao = gg * (kx * m1 + ky * m2) + f * (kx * kx + ky * ky);
        if (ao > cut * Dl) return false;
        float rDl = rsqrtf(Dl), iDl = rDl * rDl;
        float an = fmaxf(ao * iDl, 0.f);
        float ci = (gg * ah + f * af) * iDl;
        float lk = (gg * (dx * m1 + dy * m2) + f * (dx * kx + dy * ky)) * iDl;
        opl = expf(-an) * (1.f - ci / 12.f + lk * lk / 6.f) * rDl;
    } else {
        float o2 = q1 * px + q2 * py;
        float o4 = f * (dx * px + dy * py);
        float u = fminf(fmaxf((o2 + o4) / (ah + f * af), 0.f), 1.f);
        g = ga + u * (gb - ga);
        float gg = g * g;
        float D = gg * ah + f * af;
        float E = gg * o2 + o4;
        float Dl = gg * (gg * det + f * tr) + f * f;
        float c = px * dy - py * dx, c2 = c * c, cD = cut * D;
        if (c2 > cD) return false;
        float F = D - E, h = fminf(E, F);
        if (h < 0.f && h * h > cD * Dl) return false;
        float rD = rsqrtf(D), rv = rD * rsqrtf(Dl);
        float Wt = 2.f * (sigk(E * rv) + sigk(F * rv) - 1.f);
        if (!(Wt > 0.f)) return false;
        opl = expf(-c2 * rD * rD) * Wt * HSPI * rD;
    }
    float dNdL, dNdg;
    tau = P[9] * ampN(P[10], g, dNdL, dNdg) * opl;
    return true;
}

// Same as tau_fwd, and fills G[0..10] with d tau / d P[0..10].
__device__ __forceinline__ bool tau_grad(const float *P, float X, float Y, float f, float &tau, float *G) {
    float dx = P[2], dy = P[3], s11 = P[4], s12 = P[5], s22 = P[6], ga = P[7], gb = P[8];
    float K = P[9], L = P[10], cut = P[11];
    float px = X - P[0], py = Y - P[1];
    float det_r = s11 * s22 - s12 * s12, det = fmaxf(det_r, 0.f), tr = s11 + s22;
    float q1 = s22 * dx - s12 * dy, q2 = s11 * dy - s12 * dx;
    float ah_r = dx * q1 + dy * q2, ah = fmaxf(ah_r, 0.f), af = dx * dx + dy * dy;
    float g, opl;
    // adjoints (seed d tau = 1)
    float b_px = 0.f, b_py = 0.f, b_dx = 0.f, b_dy = 0.f, b_s11 = 0.f, b_s12 = 0.f, b_s22 = 0.f;
    float b_ga = 0.f, b_gb = 0.f, b_g = 0.f, b_gg = 0.f;
    float b_det = 0.f, b_tr = 0.f, b_ah = 0.f, b_af = 0.f, b_q1 = 0.f, b_q2 = 0.f;
    float dNdL, dNdg, N;
    bool point = P[15] > 0.5f;
    if (point) {
        g = 0.5f * (ga + gb);
        float gg = g * g;
        float Dl = gg * (gg * det + f * tr) + f * f;
        float kx = px - 0.5f * dx, ky = py - 0.5f * dy;
        float m1 = s22 * kx - s12 * ky, m2 = s11 * ky - s12 * kx;
        float B1 = kx * m1 + ky * m2, B2 = kx * kx + ky * ky;
        float ao = gg * B1 + f * B2;
        if (ao > cut * Dl) return false;
        float rDl = rsqrtf(Dl), iDl = rDl * rDl;
        float an_r = ao * iDl, an = fmaxf(an_r, 0.f);
        float cin = gg * ah + f * af, ci = cin * iDl;
        float A1 = dx * m1 + dy * m2, A2 = dx * kx + dy * ky;
        float lkn = gg * A1 + f * A2, lk = lkn * iDl;
        float n0 = 1.f - ci / 12.f + lk * lk / 6.f;
        float e = expf(-an);
        opl = e * n0 * rDl;
        N = ampN(L, g, dNdL, dNdg);
        float amp = K * N;
        tau = amp * opl;
        float b_opl = amp;
        float b_e = b_opl * n0 * rDl, b_n0 = b_opl * e * rDl, b_rDl = b_opl * e * n0;
        float b_an = (an_r > 0.f) ? -b_e * e : 0.f;
        float b_ci = -b_n0 / 12.f, b_lk = b_n0 * lk / 3.f;
        float b_lkn = b_lk * iDl, b_iDl = b_lk * lkn;
        float b_cin = b_ci * iDl; b_iDl += b_ci * cin;
        float b_ao = b_an * iDl; b_iDl += b_an * ao;
        b_rDl += b_iDl * 2.f * rDl;
        float b_Dl = b_rDl * (-0.5f * rDl * iDl);
        b_gg = b_ao * B1 + b_lkn * A1 + b_cin * ah + b_Dl * (2.f * gg * det + f * tr);
        float b_B1 = b_ao * gg, b_B2 = b_ao * f, b_A1 = b_lkn * gg, b_A2 = b_lkn * f;
        b_ah = b_cin * gg; b_af = b_cin * f;
        b_det = b_Dl * gg * gg; b_tr = b_Dl * gg * f;
        float b_m1 = b_A1 * dx + b_B1 * kx, b_m2 = b_A1 * dy + b_B1 * ky;
        float b_kx = b_A2 * dx + b_B1 * m1 + b_B2 * 2.f * kx;
        float b_ky = b_A2 * dy + b_B1 * m2 + b_B2 * 2.f * ky;
        b_dx += b_A1 * m1 + b_A2 * kx; b_dy += b_A1 * m2 + b_A2 * ky;
        b_s22 += b_m1 * kx; b_kx += b_m1 * s22; b_s12 -= b_m1 * ky; b_ky -= b_m1 * s12;
        b_s11 += b_m2 * ky; b_ky += b_m2 * s11; b_s12 -= b_m2 * kx; b_kx -= b_m2 * s12;
        b_px = b_kx; b_py = b_ky; b_dx -= 0.5f * b_kx; b_dy -= 0.5f * b_ky;
        b_g = b_gg * 2.f * g + K * dNdg * opl;
        b_ga = 0.5f * b_g; b_gb = 0.5f * b_g;
    } else {
        float o2 = q1 * px + q2 * py;
        float dp = dx * px + dy * py;
        float o4 = f * dp;
        float den1 = ah + f * af;
        float ur = (o2 + o4) / den1;
        float u = fminf(fmaxf(ur, 0.f), 1.f);
        g = ga + u * (gb - ga);
        float gg = g * g;
        float D = gg * ah + f * af;
        float E = gg * o2 + o4;
        float Dl = gg * (gg * det + f * tr) + f * f;
        float c = px * dy - py * dx, c2 = c * c, cD = cut * D;
        if (c2 > cD) return false;
        float F = D - E, h = fminf(E, F);
        if (h < 0.f && h * h > cD * Dl) return false;
        float rD = rsqrtf(D), rDl = rsqrtf(Dl), rv = rD * rDl;
        float t0 = E * rv, t1 = F * rv;
        float sg0 = sigk(t0), sg1 = sigk(t1);
        float Wt = 2.f * (sg0 + sg1 - 1.f);
        if (!(Wt > 0.f)) return false;
        float perp = c2 * rD * rD;
        float e = expf(-perp);
        opl = e * Wt * HSPI * rD;
        N = ampN(L, g, dNdL, dNdg);
        float amp = K * N;
        tau = amp * opl;
        float b_opl = amp;
        float b_e = b_opl * Wt * HSPI * rD, b_W = b_opl * e * HSPI * rD, b_rD = b_opl * e * Wt * HSPI;
        float b_perp = -b_e * e;
        float b_c2 = b_perp * rD * rD; b_rD += b_perp * 2.f * c2 * rD;
        float b_t0 = 2.f * b_W * sg0 * (1.f - sg0) * K_ERF * (1.f + 3.f * C_ERF * t0 * t0);
        float b_t1 = 2.f * b_W * sg1 * (1.f - sg1) * K_ERF * (1.f + 3.f * C_ERF * t1 * t1);
        float b_E = b_t0 * rv, b_F = b_t1 * rv, b_rv = b_t0 * E + b_t1 * F;
        b_rD += b_rv * rDl; float b_rDl = b_rv * rD;
        float b_D = b_F; b_E -= b_F;
        b_D += b_rD * (-0.5f * rD * rD * rD);
        float b_Dl = b_rDl * (-0.5f * rDl * rDl * rDl);
        float b_c = 2.f * c * b_c2;
        b_px += b_c * dy; b_dy += b_c * px; b_py -= b_c * dx; b_dx -= b_c * py;
        b_gg = b_Dl * (2.f * gg * det + f * tr) + b_E * o2 + b_D * ah;
        b_det = b_Dl * gg * gg; b_tr = b_Dl * gg * f;
        float b_o2 = b_E * gg, b_o4 = b_E;
        b_ah = b_D * gg; b_af = b_D * f;
        b_g = b_gg * 2.f * g + K * dNdg * opl;
        b_ga = b_g * (1.f - u); b_gb = b_g * u;
        float b_u = b_g * (gb - ga);
        if (ur > 0.f && ur < 1.f) {
            float b_ur = b_u / den1;
            b_o2 += b_ur; b_o4 += b_ur;
            float b_den1 = -b_ur * ur;
            b_ah += b_den1; b_af += b_den1 * f;
        }
        float b_dp = b_o4 * f;
        b_dx += b_dp * px; b_px += b_dp * dx; b_dy += b_dp * py; b_py += b_dp * dy;
        b_q1 = b_o2 * px; b_px += b_o2 * q1; b_q2 = b_o2 * py; b_py += b_o2 * q2;
    }
    // shared tail
    b_s11 += b_tr; b_s22 += b_tr;
    if (det_r > 0.f) { b_s11 += b_det * s22; b_s22 += b_det * s11; b_s12 -= 2.f * b_det * s12; }
    b_dx += b_af * 2.f * dx; b_dy += b_af * 2.f * dy;
    if (ah_r > 0.f) { b_dx += b_ah * q1; b_q1 += b_ah * dx; b_dy += b_ah * q2; b_q2 += b_ah * dy; }
    b_s22 += b_q1 * dx; b_dx += b_q1 * s22; b_s12 -= b_q1 * dy; b_dy -= b_q1 * s12;
    b_s11 += b_q2 * dy; b_dy += b_q2 * s11; b_s12 -= b_q2 * dx; b_dx -= b_q2 * s12;
    G[0] = -b_px; G[1] = -b_py; G[2] = b_dx; G[3] = b_dy;
    G[4] = b_s11; G[5] = b_s12; G[6] = b_s22; G[7] = b_ga; G[8] = b_gb;
    G[9] = N * opl; G[10] = K * dNdL * opl;
    return true;
}

extern "C" __global__ void rast_fwd(const float *prim, const int *ids, const int *starts,
                                    int W, int H, int TW, float f, float bg0, float bg1, float bg2,
                                    float *img, float *outT, int *outLast) {
    int X = blockIdx.x * 16 + threadIdx.x, Y = blockIdx.y * 16 + threadIdx.y;
    if (X >= W || Y >= H) return;
    int tile = blockIdx.y * TW + blockIdx.x;
    int s = starts[tile], e = starts[tile + 1];
    float T = 1.f, C0 = 0.f, C1 = 0.f, C2 = 0.f;
    int last = s;
    float fx = (float)X, fy = (float)Y;
    for (int i = s; i < e; ++i) {
        const float *P = prim + NP * (size_t)ids[i];
        float tau;
        if (!tau_fwd(P, fx, fy, f, tau)) continue;
        float alpha = fminf(-expm1f(-tau), ALPHA_MAX);
        if (!(alpha > 0.f)) continue;
        float w = alpha * T;
        C0 += P[12] * w; C1 += P[13] * w; C2 += P[14] * w;
        T *= (1.f - alpha);
        last = i + 1;
        if (T < T_MIN) break;
    }
    size_t pix = (size_t)Y * W + X;
    img[3 * pix] = C0 + T * bg0;
    img[3 * pix + 1] = C1 + T * bg1;
    img[3 * pix + 2] = C2 + T * bg2;
    outT[pix] = T;
    outLast[pix] = last;
}

extern "C" __global__ void rast_bwd(const float *prim, const int *ids, const int *starts,
                                    int W, int H, int TW, float f, float bg0, float bg1, float bg2,
                                    const float *outT, const int *outLast, const float *dimg,
                                    float *grad) {
    int X = blockIdx.x * 16 + threadIdx.x, Y = blockIdx.y * 16 + threadIdx.y;
    if (X >= W || Y >= H) return;
    int tile = blockIdx.y * TW + blockIdx.x;
    size_t pix = (size_t)Y * W + X;
    int s = starts[tile], last = outLast[pix];
    float T = outT[pix];
    float d0 = dimg[3 * pix], d1 = dimg[3 * pix + 1], d2 = dimg[3 * pix + 2];
    float B0 = bg0, B1 = bg1, B2 = bg2;
    float fx = (float)X, fy = (float)Y;
    for (int i = last - 1; i >= s; --i) {
        int id = ids[i];
        const float *P = prim + NP * (size_t)id;
        float tau, G[11];
        if (!tau_grad(P, fx, fy, f, tau, G)) continue;
        float araw = -expm1f(-tau);
        float alpha = fminf(araw, ALPHA_MAX);
        if (!(alpha > 0.f)) continue;
        T = T / (1.f - alpha);
        float w = alpha * T;
        float *g = grad + NP * (size_t)id;
        atomicAdd(g + 12, w * d0); atomicAdd(g + 13, w * d1); atomicAdd(g + 14, w * d2);
        float dLda = T * ((P[12] - B0) * d0 + (P[13] - B1) * d1 + (P[14] - B2) * d2);
        B0 = alpha * P[12] + (1.f - alpha) * B0;
        B1 = alpha * P[13] + (1.f - alpha) * B1;
        B2 = alpha * P[14] + (1.f - alpha) * B2;
        if (araw < ALPHA_MAX) {
            float dLdtau = dLda * (1.f - araw);
            if (dLdtau != 0.f)
                for (int k = 0; k < 11; ++k) atomicAdd(g + k, dLdtau * G[k]);
        }
    }
}
"""
