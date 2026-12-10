#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fetch official Unitree B2-W visual meshes via sparse shallow git clones.

Populates:
  - assets/b2w_urdf/meshes/  (17 .dae meshes from unitreerobotics/unitree_ros, ~79.4 MiB)
  - assets/b2w_mjcf/assets/  (28 .obj/.STL meshes from unitreerobotics/unitree_mujoco, ~32.1 MiB)

Raw multi-MB visual meshes are intentionally excluded from git history; pure-physics
headless training and MuJoCo Sim2Sim work out of the box via `b2w_primitive.urdf` and
`b2w_primitive.xml` even before running this script.

Usage:
  python assets/fetch_official_meshes.py                 # fetch both URDF & MJCF meshes (idempotent)
  python assets/fetch_official_meshes.py --only mjcf     # fetch only MuJoCo visual meshes (~32 MiB)
  python assets/fetch_official_meshes.py --only urdf     # fetch only Isaac Lab URDF meshes (~79 MiB)
  python assets/fetch_official_meshes.py --check         # verify local files & SHA-256 checksums offline
  python assets/fetch_official_meshes.py --local-cache /path/to/unitree_fetch
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent
URDF_MESH_DIR = ASSETS_DIR / "b2w_urdf" / "meshes"
MJCF_MESH_DIR = ASSETS_DIR / "b2w_mjcf" / "assets"

UNITREE_ROS_URL = "https://github.com/unitreerobotics/unitree_ros.git"
UNITREE_ROS_SUBPATH = "robots/b2w_description/meshes"
UNITREE_ROS_REF_COMMIT = "9f64f72886f224f1b9fb040aac9fa80c68864c99"

UNITREE_MUJOCO_URL = "https://github.com/unitreerobotics/unitree_mujoco.git"
UNITREE_MUJOCO_SUBPATH = "unitree_robots/b2w/assets"
UNITREE_MUJOCO_REF_COMMIT = "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d"

# Candidate local cache directories probed automatically before hitting GitHub HTTPS
DEFAULT_URDF_CACHE_CANDIDATES: tuple[Path, ...] = (
    Path("/home/intern/Yuhan-Wang/robot_lab/source/robot_lab/data/Robots/unitree/b2w_description/meshes"),
    Path.home() / "Yuhan-Wang" / "robot_lab" / "source" / "robot_lab" / "data" / "Robots" / "unitree" / "b2w_description" / "meshes",
    Path.home() / "robot_lab" / "source" / "robot_lab" / "data" / "Robots" / "unitree" / "b2w_description" / "meshes",
)

DEFAULT_MJCF_CACHE_CANDIDATES: tuple[Path, ...] = (
    Path("/home/intern/Yuhan-Wang/unitree_mujoco/unitree_robots/b2w/assets"),
    Path.home() / "Yuhan-Wang" / "unitree_mujoco" / "unitree_robots" / "b2w" / "assets",
    Path.home() / "unitree_mujoco" / "unitree_robots" / "b2w" / "assets",
)

# Text-format meshes whose SHA-256 is computed over canonical LF bytes so verification
# is identical across Linux/macOS LF checkouts and Windows git core.autocrlf=true CRLF checkouts.
TEXT_MESH_SUFFIXES = frozenset({".dae", ".obj"})

# Exact filenames and canonical-LF SHA-256 checksums referenced by assets/b2w_urdf/b2w_description.urdf
URDF_MESH_SHA256: dict[str, str] = {
    "FL_calf.dae": "e5656785b3981ae2fe325e8a76ff7538724b29a7e71b9359fedd5239218f413b",
    "FL_foot.dae": "1d84b9d1deb3225a6aac7154ff4a78d6e33faa7d98c7ee93a6977c6a94bb1ef6",
    "FL_hip.dae": "6eb84fd0647ae86aed557c8ec12e44c502a56ca892e061b6924f44ff4bbcac58",
    "FL_thigh.dae": "8dc0be62ea3ac04d1de915026b693d9ec0801c88c01bd211ceeeb171554dc681",
    "FR_calf.dae": "8b7e1d19a828147a24fe5d0ede135e27b9da4ab0268bf985069d3932c5a00878",
    "FR_foot.dae": "52035b4913e82932f47526b1346e64c4e0fd2c52373b3259fec1f6b3acaba5ce",
    "FR_hip.dae": "8ba46a2ddf23416ecf9508e9d78958287a59e7df352b47b6c4ec23b880f3b7db",
    "FR_thigh.dae": "8c26c85c53944ef8b41f8044575eb86843711fdebe898e9eb3ed26d028a74447",
    "RL_calf.dae": "e5656785b3981ae2fe325e8a76ff7538724b29a7e71b9359fedd5239218f413b",
    "RL_foot.dae": "9fe492ffdbedbb5626d4a086f5de3d775ddcfddf2d38e8f03f908201e7cde5eb",
    "RL_hip.dae": "f33ee7ffbc6ecd236ac9344962bd4c4f94610faed98d4f28b1e39d00e1134368",
    "RL_thigh.dae": "339ad86ed96c0b5fd6ec31071b22ecef09f9a5186f2093f37fae766a27301736",
    "RR_calf.dae": "8b7e1d19a828147a24fe5d0ede135e27b9da4ab0268bf985069d3932c5a00878",
    "RR_foot.dae": "e7c45104d3fd29c578aa3e3707ff0ac72cfeb45107f3900488ab4d5e9fa33ca6",
    "RR_hip.dae": "ae01fb34bd57c3c29a657537f7aa81c5fd7d4629cdb7ff8ffe9cc193661dd04b",
    "RR_thigh.dae": "6f8938173ffe0aeaaa005a82f082fa95994ca8d7e4e344495dcc6f21b6b2e5f4",
    "base_link.dae": "f5c0b686a93270e77a9edc7145f922b6e8e4bfc5c818ca92e9edad0d954c183a",
}

# Exact filenames and canonical-LF (.obj) / raw (.STL) SHA-256 checksums referenced by assets/b2w_mjcf/b2w.xml
MJCF_MESH_SHA256: dict[str, str] = {
    "FL_calf.STL": "13f4d59bccf7fadd4f4f779cf3f7c9a0fca210018b65f8af8b420c3051cce447",
    "FL_hip.obj": "5e3942ae305c6f9f0fa074f9c92195345948bc953a5a40e7005656730133a41a",
    "FL_thigh.obj": "b794d94f88310d331016855dcd91df3abdad965a81f668d25fcfc7cdcc85762b",
    "FL_thigh_protect.obj": "96b7881bd5664640bfea00fa74419903639f128a39fb24d8fe20a56950e11be4",
    "FL_wheel.STL": "c756f5c79c0e840c91169b6beac7f6e081b4d1cb0532d586abb1db953fd8811f",
    "FR_calf.STL": "25bb9d923f20350b82243c16b780883b17207df7800be099b83358ce494d6a58",
    "FR_hip.obj": "23b89b015a6c30bc8423a81d547ed41cfe0fa0d1d60f922c9dd8379139d22b83",
    "FR_thigh.obj": "c7caaa7ec3b143dbcda8980bd440217f30340cce739990f6883a3569b0b18af9",
    "FR_thigh_protect.obj": "9be071bbcac19c8c0d4063c7903b54fb3820e551180e297bee993e45362e1552",
    "FR_wheel.STL": "d85ad60f4d30eb073336c1f2ecbc19ba350d901f4b0de653690f33dd6d17778a",
    "RL_calf.STL": "6be9fd064e8bbc72d86f8047a82d9b788b60e58842e9d17efc040105a92b2ead",
    "RL_hip.obj": "6e2879adc22ac042a5496cc34e4b33899629bba7551409694e63ac6000c553a0",
    "RL_thigh.obj": "b794d94f88310d331016855dcd91df3abdad965a81f668d25fcfc7cdcc85762b",
    "RL_thigh_protect.obj": "96b7881bd5664640bfea00fa74419903639f128a39fb24d8fe20a56950e11be4",
    "RL_wheel.STL": "1b032811cda44f156870e3f6b39e92f3701e93e000dfcc2dcc05895725684303",
    "RR_calf.STL": "245fe111bc8ab20ff7e0290b312f70cca73da9d1a5588923682f63276bafdf69",
    "RR_hip.obj": "8518c8bc919782381dce1dcc170e5d2c0621e8bf6de40d78ec98d8b48ba8eadf",
    "RR_thigh.obj": "c7caaa7ec3b143dbcda8980bd440217f30340cce739990f6883a3569b0b18af9",
    "RR_thigh_protect.obj": "9be071bbcac19c8c0d4063c7903b54fb3820e551180e297bee993e45362e1552",
    "RR_wheel.STL": "b82e44d23fbef9cc2c91e8711a805d7e8226b1dfb191f3794d6162d2a2167b0c",
    "base_link.obj": "5bd2e7c234ca56777c7170b89baf879dad84fc68683711920eb0ef8c6c3b264f",
    "f_dc_link.obj": "24993a575ae7dbaebf21c72fc11ee91d80eb65044d19bc1ca5dc26126a1501e9",
    "f_oc_link.obj": "f6e8e5851e3b3af7dc21f87cd28e20b23217d47e342d455a4db4ef40e87e7538",
    "logo_left.obj": "0887aa24c5178af99fd95742a6177c5697f7f49eb9dd5862ca27867d66887bd2",
    "logo_right.obj": "c94c9b364a612c91521fa65f82e51fc9b1720ca9ad16740ed49d3fa3dca448e9",
    "r_dc_link.obj": "32629150f572e434cbd135de454aeaa14454871f5897fd865460b5b94d1356b7",
    "r_oc_link.obj": "c2448a40b0e697f827067ee8a3e0772b29aa48249da091b07311687253b9ca1a",
    "unitree_ladar.obj": "e951dd0f9487e378a70f4f6bed7af1912fe56d5afae3acd8ae06c39474791cfe",
}


def _sha256(path: Path) -> str:
    """Compute SHA-256 digest (canonical LF-normalized for text meshes .dae/.obj so
    checksum verification is OS/autocrlf-independent across Linux, macOS, and Windows)."""
    h = hashlib.sha256()
    normalize_lf = path.suffix.lower() in TEXT_MESH_SUFFIXES
    with path.open("rb") as f:
        if not normalize_lf:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        else:
            pending_cr = False
            for chunk in iter(lambda: f.read(1 << 20), b""):
                if pending_cr:
                    if chunk.startswith(b"\n"):
                        pending_cr = False
                    else:
                        h.update(b"\r")
                        pending_cr = False
                if chunk.endswith(b"\r"):
                    pending_cr = True
                    chunk = chunk[:-1]
                if chunk:
                    h.update(chunk.replace(b"\r\n", b"\n"))
            if pending_cr:
                h.update(b"\r")
    return h.hexdigest()


def _force_rmtree(path: Path) -> None:
    """Cross-platform rmtree that handles read-only git packfiles on Windows."""
    def _on_error(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            func(p)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_on_error)
    else:
        shutil.rmtree(path, onerror=_on_error)


def _run_git(args: list[str], cwd: Path | None = None) -> None:
    cmd = ["git", *args]
    res = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr.strip()}")


def verify_target(label: str, dst_dir: Path, expected: dict[str, str], check_hash: bool = True) -> tuple[bool, list[str]]:
    missing: list[str] = []
    mismatched: list[str] = []
    for fname, ref_hash in expected.items():
        p = dst_dir / fname
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(fname)
        elif check_hash:
            got = _sha256(p)
            if got != ref_hash:
                mismatched.append(f"{fname} (expected {ref_hash[:12]}..., got {got[:12]}...)")
    ok = (not missing) and (not mismatched)
    notes: list[str] = []
    if missing:
        notes.append(f"[{label}] missing {len(missing)}/{len(expected)} files (e.g. {', '.join(missing[:3])})")
    if mismatched:
        notes.append(f"[{label}] SHA-256 mismatch on {len(mismatched)} file(s): {mismatched[0]}")
    if ok:
        total_mb = sum((dst_dir / f).stat().st_size for f in expected) / (1024 * 1024)
        notes.append(f"[{label}] OK: {len(expected)}/{len(expected)} files verified ({total_mb:.2f} MiB) in {dst_dir}")
    return ok, notes


def _find_auto_cache_dir(
    env_var: str,
    candidates: tuple[Path, ...],
    expected: dict[str, str],
) -> Path | None:
    """Return the first local directory containing all expected non-empty mesh files."""
    search: list[Path] = []
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        search.append(Path(env_val))
    search.extend(candidates)
    for cand in search:
        if not cand.is_dir():
            continue
        if all((cand / f).is_file() and (cand / f).stat().st_size > 0 for f in expected):
            return cand
    return None


def fetch_sparse_meshes(
    label: str,
    repo_url: str,
    subpath: str,
    dst_dir: Path,
    expected: dict[str, str],
    *,
    force: bool = False,
    verify: bool = True,
    local_repo: Path | None = None,
    local_mesh_dir: Path | None = None,
    auto_cache_env: str = "",
    auto_cache_candidates: tuple[Path, ...] = (),
    use_symlink: bool = False,
    all_upstream: bool = False,
) -> None:
    if not force:
        ok, notes = verify_target(label, dst_dir, expected, check_hash=verify)
        if ok:
            print(notes[0])
            return

    dst_dir.mkdir(parents=True, exist_ok=True)

    resolved_mesh_dir = local_mesh_dir
    if resolved_mesh_dir is None and local_repo is None and auto_cache_candidates:
        resolved_mesh_dir = _find_auto_cache_dir(auto_cache_env, auto_cache_candidates, expected)

    if resolved_mesh_dir is not None and resolved_mesh_dir.is_dir():
        action = "symlinking" if use_symlink else "copying"
        print(f"[{label}] {action} from local cached meshes {resolved_mesh_dir} -> {dst_dir}")
        _copy_meshes(resolved_mesh_dir, dst_dir, expected, all_upstream=all_upstream, use_symlink=use_symlink)
    elif local_repo is not None:
        src_dir = local_repo / subpath
        if not src_dir.is_dir():
            raise FileNotFoundError(f"[{label}] local cache subpath not found: {src_dir}")
        action = "symlinking" if use_symlink else "copying"
        print(f"[{label}] {action} from local cache {src_dir} -> {dst_dir}")
        _copy_meshes(src_dir, dst_dir, expected, all_upstream=all_upstream, use_symlink=use_symlink)
    else:
        if shutil.which("git") is None:
            raise RuntimeError("`git` executable not found in PATH; install git or pass --local-cache.")
        tmp = Path(tempfile.mkdtemp(prefix=f"b2w_fetch_{label}_"))
        try:
            clone_dir = tmp / label
            print(f"[{label}] sparse cloning {repo_url} ({subpath}) ...")
            _run_git(
                [
                    "clone",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--sparse",
                    repo_url,
                    str(clone_dir),
                ]
            )
            _run_git(["sparse-checkout", "set", subpath], cwd=clone_dir)
            src_dir = clone_dir / subpath
            if not src_dir.is_dir():
                raise FileNotFoundError(f"[{label}] sparse checkout did not produce {src_dir}")
            _copy_meshes(src_dir, dst_dir, expected, all_upstream=all_upstream, use_symlink=False)
        finally:
            _force_rmtree(tmp)

    ok, notes = verify_target(label, dst_dir, expected, check_hash=verify)
    for line in notes:
        print(line)
    if not ok:
        if verify:
            print(
                f"[{label}] WARNING: verification reported mismatches (upstream repo may have updated meshes; "
                f"pass --no-verify to allow upstream mesh changes).",
                file=sys.stderr,
            )
            sys.exit(1)
        sys.exit(1)


def _copy_meshes(
    src_dir: Path,
    dst_dir: Path,
    expected: dict[str, str],
    *,
    all_upstream: bool,
    use_symlink: bool = False,
) -> None:
    if all_upstream:
        names = sorted(p.name for p in src_dir.iterdir() if p.is_file())
    else:
        names = sorted(expected.keys())
    copied = 0
    for name in names:
        src = (src_dir / name).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Expected upstream mesh file missing: {src}")
        dst = dst_dir / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if use_symlink:
            try:
                dst.symlink_to(src)
            except OSError:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)
        copied += 1
    verb = "linked/copied" if use_symlink else "copied"
    print(f"  {verb} {copied} mesh file(s) -> {dst_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch official Unitree B2-W visual meshes (URDF + MJCF).")
    p.add_argument(
        "--only",
        choices=("all", "urdf", "mjcf"),
        default="all",
        help="Which mesh set to fetch/check (default: all).",
    )
    p.add_argument("--force", action="store_true", help="Re-download/copy even if all files already exist.")
    p.add_argument("--check", action="store_true", help="Verify local mesh files & SHA-256 without downloading.")
    p.add_argument("--no-verify", action="store_true", help="Skip SHA-256 hash checks (presence/non-empty only).")
    p.add_argument(
        "--local-cache",
        type=Path,
        default=None,
        help="Optional directory containing pre-cloned `unitree_ros/` and/or `unitree_mujoco/` checkouts.",
    )
    p.add_argument(
        "--urdf-cache-dir",
        type=Path,
        default=None,
        help="Optional existing directory containing the 17 official B2-W `.dae` meshes (e.g. from robot_lab).",
    )
    p.add_argument(
        "--mjcf-cache-dir",
        type=Path,
        default=None,
        help="Optional existing directory containing the 28 official B2-W `.obj`/`.STL` meshes.",
    )
    p.add_argument(
        "--symlink",
        action="store_true",
        help="Symlink instead of copying when populating from a local cache (falls back to copy if unsupported).",
    )
    p.add_argument(
        "--all-upstream",
        action="store_true",
        help="Copy all upstream files in the mesh directory (including unreferenced duplicates like trunk.dae).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    verify = not args.no_verify
    targets: list[tuple[str, str, str, Path, dict[str, str], str, Path | None, str, tuple[Path, ...]]] = []
    if args.only in ("all", "urdf"):
        targets.append(
            (
                "urdf",
                UNITREE_ROS_URL,
                UNITREE_ROS_SUBPATH,
                URDF_MESH_DIR,
                URDF_MESH_SHA256,
                "unitree_ros",
                args.urdf_cache_dir,
                "B2W_URDF_MESH_CACHE",
                DEFAULT_URDF_CACHE_CANDIDATES,
            )
        )
    if args.only in ("all", "mjcf"):
        targets.append(
            (
                "mjcf",
                UNITREE_MUJOCO_URL,
                UNITREE_MUJOCO_SUBPATH,
                MJCF_MESH_DIR,
                MJCF_MESH_SHA256,
                "unitree_mujoco",
                args.mjcf_cache_dir,
                "B2W_MJCF_MESH_CACHE",
                DEFAULT_MJCF_CACHE_CANDIDATES,
            )
        )

    if args.check:
        all_ok = True
        for label, _url, _sub, dst_dir, expected, _repo_dir, _mesh_dir, _env, _cands in targets:
            ok, notes = verify_target(label, dst_dir, expected, check_hash=verify)
            for line in notes:
                print(line)
            all_ok = all_ok and ok
        return 0 if all_ok else 1

    for label, url, sub, dst_dir, expected, repo_dir, mesh_dir, env_var, cands in targets:
        local_repo = (args.local_cache / repo_dir) if args.local_cache else None
        fetch_sparse_meshes(
            label,
            url,
            sub,
            dst_dir,
            expected,
            force=args.force,
            verify=verify,
            local_repo=local_repo,
            local_mesh_dir=mesh_dir,
            auto_cache_env=env_var,
            auto_cache_candidates=cands,
            use_symlink=args.symlink,
            all_upstream=args.all_upstream,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
