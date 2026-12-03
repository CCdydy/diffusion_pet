"""The five NeuralFur animals: which release mesh, which ARTEMIS frame, how the mesh is placed in the cameras, the
patch-pack parameters and the case settings. Read by prepare_neuralfur.sh and build_case.py.

    python pipeline/prepare/animals.py <animal>            # shell assignments (eval in bash)

Frames are the ones the NeuralFur release README names (beagle_dog s1/210, whiteTiger roaringwalk/5, fox walk/0,
panda walk/0, cat walk_final/0). The beagle uses DFA img/s1/210; img/s1_24fps/210 (= s1 frame 350, a different pose)
is NOT the frame of NeuralFur's beagle mesh. The panda is not fetched: NeuralFur ships its own processed views of it
(panda_processed_GH2/walk, mesh frame, cameras with y pointing down, flipped here).

Patch packs: build_geodesic_patchpack.py with these arguments rebuilds the packs of the paper bit for bit
(seeds and counts recovered from the stored packs; the beagle's 90000 candidates = --npatch 1800 x
--candidate_mult 50, any split with npatch > 1472 gives the same pack). The shipped part labels
(data/neuralfur/<animal>_patch_region.npz) are in the order of these packs.
"""
import shlex
import sys

COMMON_PACK = ["--nroots", "240000", "--base_radius", "0.035"]

ANIMALS = {
    "beagle": dict(
        release="beagle_dog", mesh="furless_reshaped.obj",
        artemis=dict(zip="beagle_dog.zip", animal="beagle_dog", motion="s1", frame=210),
        register=dict(tool="neus", mesh="neus.obj", W=480, H=270),
        pack=["--npatch", "1800", "--candidate_mult", "50", "--nroots", "260000", "--base_radius", "0.033",
              "--seed", "7", "--max_backfill", "350"],
        strand_radius=187.4e-6, register_outline="mask+ink"),
    "cat": dict(
        release="cat", mesh="furless_reshaped.obj",
        artemis=dict(zip="cat.zip", animal="cat", motion="walk_final", frame=0),
        register=dict(tool="furless", mesh="furless_reshaped.obj", W=1920, H=1080),
        pack=["--npatch", "1500"] + COMMON_PACK + ["--seed", "21", "--max_backfill", "350"],
        strand_radius=216.7e-6, register_outline="mask+ink"),
    "fox": dict(
        release="fox", mesh="furless_reshaped.obj",
        artemis=dict(zip="fox.zip", animal="fox", motion="walk", frame=0),
        register=dict(tool="neus", mesh="neus.obj", W=480, H=270),
        pack=["--npatch", "1400"] + COMMON_PACK,
        strand_radius=1.69e-4, register_outline="mask+ink"),
    "panda": dict(
        release="panda", mesh="furless.obj",
        artemis=dict(zip="", animal="panda", motion="walk", frame=0, views="panda_processed_GH2/walk"),
        register=None,
        pack=["--npatch", "1500"] + COMMON_PACK + ["--seed", "23", "--max_backfill", "350"],
        strand_radius=399.8e-6, register_outline="mask"),
    "whiteTiger": dict(
        release="whiteTiger", mesh="furless_reshaped.obj",
        artemis=dict(zip="whiteTiger.zip", animal="whiteTiger", motion="roaringwalk", frame=5),
        register=dict(tool="furless", mesh="furless_reshaped.obj", W=1920, H=1080),
        pack=["--npatch", "1500"] + COMMON_PACK + ["--seed", "24", "--max_backfill", "350"],
        strand_radius=320.7e-6, register_outline="mask+ink"),
}
SPLITS = {"fit": ["%04d" % i for i in range(0, 36, 3)],
          "development": ["%04d" % i for i in range(1, 36, 3)],
          "reserved_diagnostic": ["%04d" % i for i in range(2, 36, 3)]}


def shell(animal):
    c = ANIMALS[animal]
    art, reg = c["artemis"], c["register"] or {}
    v = dict(NF_RELEASE=c["release"], NF_MESH=c["mesh"], ART_ZIP=art["zip"], ART_ANIMAL=art["animal"],
             ART_MOTION=art["motion"], ART_FRAME=str(art["frame"]), ART_VIEWS=art.get("views", ""),
             REG_TOOL=reg.get("tool", ""), REG_MESH=reg.get("mesh", ""), REG_W=str(reg.get("W", "")), REG_H=str(reg.get("H", "")),
             PACK_ARGS=" ".join(c["pack"]))
    return "\n".join("%s=%s" % (k, shlex.quote(x)) for k, x in v.items())


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ANIMALS:
        sys.exit("usage: animals.py {%s}" % ",".join(ANIMALS))
    print(shell(sys.argv[1]))
