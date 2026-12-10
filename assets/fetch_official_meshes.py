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

# Exact filenames and SHA-256 checksums referenced by assets/b2w_urdf/b2w_description.urdf
URDF_MESH_SHA256: dict[str, str] = {
    "FL_calf.dae": "cf4dae4597684c197b5def5c40078e3b51a7c1da2f56485f1dafd6943fa962d4",
    "FL_foot.dae": "bdc72fd044c33e74df5584dd377c4aca8cbd7c11d415da2dd0d27387f869c538",
    "FL_hip.dae": "f73ea3b0690942ad26f29e37d8fa153d84050477beb0e1ca0788df900fcb8142",
    "FL_thigh.dae": "4a44a9ae1aad0c1666b373835782bdabb76730d0f7a7c80380d955ec98a385b6",
    "FR_calf.dae": "9a25536958da92fd9a18eac178bd569ae97725c42af9ea1915ae25d3d5240b0d",
    "FR_foot.dae": "de8388327b9ecd0b022b1d9b1d3e617fce402a33cf6b22697c8bb2cd76d0298d",
    "FR_hip.dae": "06980e669857f6a96a26be09ddbb83e1f17d94402ffb05677c907a5c67feb2c7",
    "FR_thigh.dae": "3a35e2cd088bb886dc7d181eb51df64cb9ea1553b88867cba9bdb9492b196ccd",
    "RL_calf.dae": "cf4dae4597684c197b5def5c40078e3b51a7c1da2f56485f1dafd6943fa962d4",
    "RL_foot.dae": "56f9a187a365be3e27ccfa43d0d8a5620ac8d3fb9b74811a75c76b9992a708eb",
    "RL_hip.dae": "68d92085b787fce9dc0b2b8bf17b736a495cb14d182ce10d7004b3259db2fb42",
    "RL_thigh.dae": "fcc47c4b24c4aa47e243158a64664c01752fe620d463ee95104c06d82a0a89cc",
    "RR_calf.dae": "9a25536958da92fd9a18eac178bd569ae97725c42af9ea1915ae25d3d5240b0d",
    "RR_foot.dae": "1efbcda0413574a8903bde0ecb24727921d77ffb20a2f5bdb7376f7c10a1c572",
    "RR_hip.dae": "4978221ef20418eb05d22f7692808286be2c2120b83bd5dc58169d0c36204075",
    "RR_thigh.dae": "057c7c299aaa27c7ede7b8c5179c298f59124cdc4cf50f97636c2df21cd1f8db",
    "base_link.dae": "d08d36f15e5da4d48b4f8bb2b57d13e7e4e006bc79fe39a142bab95b6ea2cf4b",
}

# Exact filenames and SHA-256 checksums referenced by assets/b2w_mjcf/b2w.xml
MJCF_MESH_SHA256: dict[str, str] = {
    "FL_calf.STL": "13f4d59bccf7fadd4f4f779cf3f7c9a0fca210018b65f8af8b420c3051cce447",
    "FL_hip.obj": "1167328d99acc0058c0550bf5f00f9711fc81a91e1ecfe0204e5ef1133b07874",
    "FL_thigh.obj": "397dbf439a4f5c9d79a646d2db732b05d5232b2614bbc1ee934ce084ad104fd2",
    "FL_thigh_protect.obj": "4e30789b1f8d038e877d209274921adc33a7dbb47c1d0fe9bd3612129353f9af",
    "FL_wheel.STL": "c756f5c79c0e840c91169b6beac7f6e081b4d1cb0532d586abb1db953fd8811f",
    "FR_calf.STL": "25bb9d923f20350b82243c16b780883b17207df7800be099b83358ce494d6a58",
    "FR_hip.obj": "6e9b9811869b40a8945b2937f5442985544f671fa3f5b120af08245eff07890f",
    "FR_thigh.obj": "df5df734cd709a6afe6ebeb91afd3a5fb4ab0732726df8013ccb258ac44f2525",
    "FR_thigh_protect.obj": "05f04a1026dae8d534e88aa6f85e4be8b20b7cea88f9fd42aa19fe40912311c1",
    "FR_wheel.STL": "d85ad60f4d30eb073336c1f2ecbc19ba350d901f4b0de653690f33dd6d17778a",
    "RL_calf.STL": "6be9fd064e8bbc72d86f8047a82d9b788b60e58842e9d17efc040105a92b2ead",
    "RL_hip.obj": "04304bef44f50f70ffcc8db70125d574320f3c34cc9dd2ac24a4792a8bc98973",
    "RL_thigh.obj": "397dbf439a4f5c9d79a646d2db732b05d5232b2614bbc1ee934ce084ad104fd2",
    "RL_thigh_protect.obj": "4e30789b1f8d038e877d209274921adc33a7dbb47c1d0fe9bd3612129353f9af",
    "RL_wheel.STL": "1b032811cda44f156870e3f6b39e92f3701e93e000dfcc2dcc05895725684303",
    "RR_calf.STL": "245fe111bc8ab20ff7e0290b312f70cca73da9d1a5588923682f63276bafdf69",
    "RR_hip.obj": "647c8d23ac4f6fb5d39abc06eda571a7043eece2162ad934b5b7b23e23f4687c",
    "RR_thigh.obj": "df5df734cd709a6afe6ebeb91afd3a5fb4ab0732726df8013ccb258ac44f2525",
    "RR_thigh_protect.obj": "05f04a1026dae8d534e88aa6f85e4be8b20b7cea88f9fd42aa19fe40912311c1",
    "RR_wheel.STL": "b82e44d23fbef9cc2c91e8711a805d7e8226b1dfb191f3794d6162d2a2167b0c",
    "base_link.obj": "b8eb8598b1a3ac8d42020fde4202b0cda505ae9e89f977be5408de63e7b5d138",
    "f_dc_link.obj": "20ecdec2d7ed95c9fb75acf6b24b84fd1dc25f1b52fc08a13ae5b4bdf2e65074",
    "f_oc_link.obj": "3e0f1e3ced2dbf0803906fb9b67ad9c471cbcacfbf760b00844947d85800063c",
    "logo_left.obj": "695e824930ac28828cdb723a4fc15e323c9f9ffc84fd5caa465806bf0a75f896",
    "logo_right.obj": "e044dd85cb16c6eb51f3f42bad9b935049b63d7070b760d18638364204ec590a",
    "r_dc_link.obj": "cc9c25a320191caf59acd808ae60a3f5e1b5fe588b1ce1f04b95987233ba3a02",
    "r_oc_link.obj": "5d3b6fc9442d38e537b85a383ce7cc9c091c48968f4ff53b65cc79678f900d93",
    "unitree_ladar.obj": "d4d1db2eb911cad09a8509afa6f15d5b167251d66b79f46e7c13cc7ea04afe6c",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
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
