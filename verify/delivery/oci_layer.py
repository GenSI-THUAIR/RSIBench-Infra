"""Apply an agent-submitted OCI filesystem layer onto a target rootfs.

Submissions are gzip-compressed OCI layers (`submit_oci.tar.gz`, media type
`application/vnd.oci.image.layer.v1.tar+gzip`) with paths relative to rootfs,
`.wh.<name>` whiteouts, and `.wh..wh..opq` opaque directory markers.

Follows OCI image-spec layer semantics: preflight validates the entire archive
and simulates every whiteout/type replacement/link read-only before mutating
rootfs. Preserves mode, uid/gid (as root), and mtime; rejects device/FIFO
entries and forbidden path prefixes.

Example:
  python3 verify/delivery/oci_layer.py submit_oci.tar.gz /tmp/rootfs usr/lib/cuda
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
import stat
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

LAYER_ARTIFACT = "submit_oci.tar.gz"
LAYER_MEDIA_TYPE = "application/vnd.oci.image.layer.v1.tar+gzip"
MAX_LAYER_BYTES = 100 * 1024 * 1024        # Max compressed blob size
MAX_UNPACKED_BYTES = 1024 * 1024 * 1024    # Max uncompressed tar stream size (gzip-bomb guard)
WHITEOUT_PREFIX = ".wh."
OPAQUE_MARKER = ".wh..wh..opq"
# Base forbidden prefixes relative to rootfs: kernel/device/runtime state and Harbor logs.
FORBIDDEN = ("proc", "sys", "dev", "run", "logs")
_ALLOWED_TYPES = {
    tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE, tarfile.SYMTYPE, tarfile.LNKTYPE,
}


class LayerError(ValueError):
    """Raised when a layer violates the delivery contract; rootfs remains untouched."""


@dataclass
class LayerPlan:
    """Validated layer plan: whiteouts execute before regular entries."""

    layer_sha256: str
    diff_id: str
    size_bytes: int
    unpacked_bytes: int
    whiteouts: list[str] = field(default_factory=list)      # Relative paths to remove
    opaque_dirs: list[str] = field(default_factory=list)    # Relative directories to clear
    entries: list[tarfile.TarInfo] = field(default_factory=list)


def _normalize(name: str) -> str:
    """Normalize a tar member path relative to rootfs; raise LayerError on invalid forms."""
    if "\0" in name:
        raise LayerError("layer member path contains NUL")
    if name.startswith("/"):
        raise LayerError(f"layer member cannot be an absolute path: {name!r}")
    parts = [p for p in PurePosixPath(name).parts if p != "."]
    if not parts:
        raise LayerError(f"layer member path is empty: {name!r}")
    if any(p == ".." or p == "" for p in parts):
        raise LayerError(f"layer member path contains '..': {name!r}")
    if any(p.startswith(WHITEOUT_PREFIX) for p in parts[:-1]):
        raise LayerError(f"whiteout marker may only appear in the final path component: {name!r}")
    return "/".join(parts)


def _is_forbidden(relative: str, forbidden: tuple[str, ...]) -> bool:
    """Return True if relative falls within any forbidden prefix."""
    return any(relative == p or relative.startswith(p + "/") for p in forbidden)


def _hash_and_measure(layer_path: Path) -> tuple[str, str, int, int]:
    """Stream-compute compressed blob sha256, uncompressed diff_id, and byte sizes."""
    blob = hashlib.sha256()
    diff = hashlib.sha256()
    size = 0
    unpacked = 0
    with layer_path.open("rb") as raw:
        while chunk := raw.read(1 << 20):
            blob.update(chunk)
            size += len(chunk)
            if size > MAX_LAYER_BYTES:
                raise LayerError(f"compressed layer size {size} exceeds limit {MAX_LAYER_BYTES}")
    with gzip.open(layer_path, "rb") as stream:
        while chunk := stream.read(1 << 20):
            diff.update(chunk)
            unpacked += len(chunk)
            if unpacked > MAX_UNPACKED_BYTES:
                raise LayerError(f"uncompressed layer size exceeds limit {MAX_UNPACKED_BYTES}")
    return f"sha256:{blob.hexdigest()}", f"sha256:{diff.hexdigest()}", size, unpacked


def inspect_layer(layer_path: Path, forbidden: tuple[str, ...] = ()) -> LayerPlan:
    """Validate the entire layer read-only and return an application plan without mutating rootfs."""
    layer_sha256, diff_id, size, unpacked = _hash_and_measure(layer_path)
    banned = FORBIDDEN + tuple(_normalize(p) for p in forbidden)
    plan = LayerPlan(layer_sha256, diff_id, size, unpacked)
    seen: dict[str, tarfile.TarInfo] = {}
    members: set[str] = set()
    with tarfile.open(layer_path, "r:gz") as tar:
        for member in tar:
            # `tar -C upper .` includes a `./` root entry: valid no-op without modifying `/` attributes.
            if member.isdir() and all(p == "." for p in PurePosixPath(member.name).parts):
                continue
            relative = _normalize(member.name)
            if relative in members:
                raise LayerError(f"duplicate layer member path: {relative}")
            members.add(relative)
            if (member.size < 0 or not 0 <= member.uid < 2**32 - 1
                    or not 0 <= member.gid < 2**32 - 1 or not math.isfinite(member.mtime)):
                raise LayerError(f"invalid layer member metadata: {relative}")
            if member.issparse():
                raise LayerError(f"sparse tar members are not supported: {relative}")
            name = PurePosixPath(relative).name
            if name.startswith(WHITEOUT_PREFIX) and (not member.isfile() or member.size != 0):
                raise LayerError(f"whiteout must be an empty regular file: {relative}")
            parent = str(PurePosixPath(relative).parent)
            parent = "" if parent == "." else parent
            # Forbidden-path checks apply to whiteout/opaque targets rather than marker names.
            if name == OPAQUE_MARKER:
                if not parent:
                    raise LayerError("opaque marker on rootfs root is forbidden (would wipe /)")
                if _is_forbidden(parent, banned):
                    raise LayerError(f"opaque marker targets forbidden path: {parent}")
                plan.opaque_dirs.append(parent)
                continue
            if name.startswith(WHITEOUT_PREFIX):
                target = name[len(WHITEOUT_PREFIX):]
                if not target or target in (".", "..") or target.startswith(WHITEOUT_PREFIX):
                    raise LayerError(f"invalid whiteout name: {relative}")
                target = f"{parent}/{target}" if parent else target
                if _is_forbidden(target, banned):
                    raise LayerError(f"whiteout targets forbidden path: {target}")
                plan.whiteouts.append(target)
                continue
            if _is_forbidden(relative, banned):
                raise LayerError(f"layer touches forbidden path: {relative}")
            if member.type not in _ALLOWED_TYPES:
                raise LayerError(f"disallowed layer member type ({member.type!r}): {relative}")
            if member.islnk():
                link = _normalize(member.linkname)
                if link not in seen or not (seen[link].isfile() or seen[link].islnk()):
                    raise LayerError(f"hardlink target must precede entry in this layer and be a regular file: {relative} -> {link}")
            if member.issym() and (member.linkname == "" or "\0" in member.linkname):
                raise LayerError(f"symlink target is empty or contains NUL: {relative}")
            member.name = relative
            seen[relative] = member
            plan.entries.append(member)
    return plan


class _PlannedRoot:
    """Read-only simulation of post-layer path types without copying base files or mutating rootfs."""

    def __init__(self, root: Path, banned: tuple[str, ...]):
        self.root = root.resolve()
        self.banned = banned
        self.nodes: dict[str, tuple[str, str] | None] = {}
        self.hidden: set[str] = set()

    def node(self, path: str) -> tuple[str, str] | None:
        """Return simulated (kind, linkname), falling back to base rootfs lstat."""
        if not path:
            return ("dir", "")
        if path in self.nodes:
            return self.nodes[path]
        if any(path == p or path.startswith(p + "/") for p in self.hidden):
            return None
        target = self.root / path
        try:
            mode = target.lstat().st_mode
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(mode):
            return ("symlink", os.readlink(target))
        if stat.S_ISDIR(mode):
            return ("dir", "")
        return ("file" if stat.S_ISREG(mode) else "special", "")

    def resolve(self, relative: str, depth: int = 0) -> str:
        """Resolve parent directories against the simulated tree, blocking rootfs escapes and forbidden paths."""
        if depth > 40:
            raise LayerError(f"parent directory symlink loop: {relative}")
        parts = PurePosixPath(relative).parts
        current = ""
        for part in parts[:-1]:
            current = f"{current}/{part}" if current else part
            value = self.node(current)
            if value and value[0] == "symlink":
                # Relative symlink targets resolve from link parent; absolute targets must stay within rootfs.
                target = Path(os.path.normpath((self.root / current).parent / value[1]))
                if not target.is_relative_to(self.root):
                    raise LayerError(f"path escapes rootfs via symlink: {relative}")
                link = target.relative_to(self.root).as_posix()
                current = self.resolve(link + "/.probe", depth + 1).removesuffix("/.probe")
                if current == ".probe":
                    current = ""
                value = self.node(current)
            if _is_forbidden(current, self.banned):
                raise LayerError(f"path enters forbidden directory via symlink: {relative}")
            if value is None or value[0] != "dir":
                raise LayerError(f"parent directory missing or not a directory in rootfs: {relative}")
        result = f"{current}/{parts[-1]}" if current else parts[-1]
        if _is_forbidden(result, self.banned):
            raise LayerError(f"layer touches forbidden path: {relative}")
        return result

    def replace(self, path: str, value: tuple[str, str] | None, destructive: bool) -> None:
        """Update simulated node while protecting ancestors of forbidden paths from destructive replacements."""
        if destructive:
            if any(p == path or p.startswith(path + "/") for p in self.banned):
                raise LayerError(f"cannot replace or clear ancestor of forbidden path: {path}")
            target = self.root / path
            if target.is_dir() and not target.is_symlink():
                for base, dirs, _ in os.walk(target, followlinks=False):
                    if os.path.ismount(base) or any(os.path.ismount(Path(base) / d) for d in dirs):
                        raise LayerError(f"cannot remove mounted directory: {path}")
            self.hidden.add(path)
            self.nodes = {p: v for p, v in self.nodes.items() if not p.startswith(path + "/")}
        self.nodes[path] = value


def _preflight(plan: LayerPlan, root: Path, banned: tuple[str, ...]):
    """Simulate the full layer and return resolved whiteout/opaque/write paths without mutating rootfs."""
    tree = _PlannedRoot(root, banned)
    whiteouts: list[str] = []
    opaque: list[str] = []
    writes: list[tuple[tarfile.TarInfo, str]] = []
    for relative in plan.whiteouts:
        target = tree.resolve(relative)
        if tree.node(target) is None:
            raise LayerError(f"whiteout target does not exist in rootfs (base mismatch?): {relative}")
        tree.replace(target, None, destructive=True)
        whiteouts.append(target)
    for relative in plan.opaque_dirs:
        target = tree.resolve(relative)
        if tree.node(target) != ("dir", ""):
            raise LayerError(f"opaque marker target is not a directory: {relative}")
        tree.replace(target, ("dir", ""), destructive=True)
        opaque.append(target)
    for member in plan.entries:
        target = tree.resolve(member.name)
        old = tree.node(target)
        if member.islnk():
            link = tree.resolve(_normalize(member.linkname))
            if tree.node(link) != ("file", "") or link == target:
                raise LayerError(f"hardlink target is not an existing regular file: {member.name}")
            member.linkname = link
        kind = "dir" if member.isdir() else "symlink" if member.issym() else "file"
        tree.replace(target, (kind, member.linkname if member.issym() else ""),
                     destructive=old is not None and not (kind == "dir" and old[0] == "dir"))
        # Newly created directories must not expose deleted lower children at the same path.
        if old is None and kind == "dir":
            tree.hidden.add(target)
        writes.append((member, target))
    return whiteouts, opaque, writes


def _remove(path: Path) -> None:
    """Remove a file, symlink, or directory tree without following symlinks."""
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)


def _write_entry(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path,
                 rootfs: Path, chown: bool) -> None:
    """Apply one regular entry per OCI semantics, replacing any prior entry of a different type."""
    keep_dir = member.isdir() and target.is_dir() and not target.is_symlink()
    if (target.is_symlink() or target.exists()) and not keep_dir:
        _remove(target)
    if member.isdir():
        # Restore directory permissions/mtime after writing children so read-only dirs do not block writes.
        target.mkdir(exist_ok=True)
        return
    elif member.issym():
        os.symlink(member.linkname, target)
    elif member.islnk():
        os.link(rootfs / _normalize(member.linkname), target)
    else:
        source = tar.extractfile(member)
        if source is None:
            raise LayerError(f"unable to read layer member content: {member.name}")
        with target.open("wb") as sink:
            shutil.copyfileobj(source, sink)
    _attributes(member, target, chown)


def _attributes(member: tarfile.TarInfo, target: Path, chown: bool) -> None:
    """Restore owner, mode, and mtime; chown before chmod so setuid/setgid bits survive."""
    if chown:
        os.lchown(target, member.uid, member.gid)
    if not member.issym():
        os.chmod(target, member.mode & 0o7777)
    os.utime(target, (member.mtime, member.mtime), follow_symlinks=False)


def apply_oci_layer(layer_path: Path, rootfs: Path,
                    forbidden: tuple[str, ...] = ()) -> dict[str, object]:
    """Validate and apply an OCI layer onto rootfs (whiteouts/opaques first) and return an audit summary."""
    if not rootfs.is_dir():
        raise LayerError(f"rootfs is not a directory: {rootfs}")
    plan = inspect_layer(layer_path, forbidden)
    banned = FORBIDDEN + tuple(_normalize(p) for p in forbidden)
    rootfs = rootfs.resolve()
    archive = layer_path.resolve()
    if archive.is_relative_to(rootfs):
        banned += (archive.relative_to(rootfs).as_posix(),)
    whiteouts, opaque, writes = _preflight(plan, rootfs, banned)
    chown = os.geteuid() == 0
    for relative in whiteouts:
        _remove(rootfs / relative)
    for relative in opaque:
        for child in (rootfs / relative).iterdir():
            _remove(child)
    directories: dict[str, tarfile.TarInfo] = {}
    with tarfile.open(layer_path, "r:gz") as tar:
        for member, relative in writes:
            _write_entry(tar, member, rootfs / relative, rootfs, chown)
            # Do not restore stale directory attributes if a later entry replaced the directory.
            if not member.isdir():
                directories = {p: m for p, m in directories.items()
                               if p != relative and not p.startswith(relative + "/")}
            else:
                directories[relative] = member
    for relative in sorted(directories, key=lambda p: p.count("/"), reverse=True):
        _attributes(directories[relative], rootfs / relative, chown)
    return {
        "media_type": LAYER_MEDIA_TYPE,
        "layer_sha256": plan.layer_sha256,
        "diff_id": plan.diff_id,
        "size_bytes": plan.size_bytes,
        "unpacked_bytes": plan.unpacked_bytes,
        "entries": len(plan.entries),
        "whiteouts": plan.whiteouts,
        "opaque_dirs": plan.opaque_dirs,
        "owner_preserved": chown,
    }


def main(argv: list[str]) -> None:
    """CLI: `oci_layer.py <layer.tar.gz> <rootfs> [extra_forbidden_csv]` prints the JSON summary."""
    if len(argv) not in (3, 4):
        raise SystemExit("Usage: oci_layer.py <layer.tar.gz> <rootfs> [forbidden,paths]")
    forbidden = tuple(p for p in (argv[3].split(",") if len(argv) == 4 else []) if p)
    summary = apply_oci_layer(Path(argv[1]), Path(argv[2]), forbidden)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv)
