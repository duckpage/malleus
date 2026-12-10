#!/bin/sh
# Installs Malleus for the current user, without a container runtime (#245):
#
#   curl -fsSL https://raw.githubusercontent.com/duckpage/malleus/main/deploy/install.sh | sh
#
# MALLEUS_VERSION=v0.3.0 picks a release (default: the latest), MALLEUS_PREFIX the place (default: ~/.local).
# `sh install.sh malleus-<version>-linux-x86_64.tar.xz` installs a tarball already downloaded.
# The release goes to $PREFIX/lib/malleus/<version>, `malleus` to $PREFIX/bin; the previous release is kept.
set -eu

REPO=duckpage/malleus
PREFIX="${MALLEUS_PREFIX:-$HOME/.local}"

die() { echo "install: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "this needs '$1'"; }

[ "$(uname -s)" = Linux ] || die "Malleus runs on Linux"
[ "$(uname -m)" = x86_64 ] || die "the release is built for x86_64, this machine is $(uname -m)"
need tar
need xz
need sha256sum

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

if [ $# -ge 1 ]; then
    tarball=$1
    [ -f "$tarball" ] || die "no such file: $tarball"
    if [ -f "$tarball.sha256" ]; then
        (cd "$(dirname "$tarball")" && sha256sum -c "$(basename "$tarball").sha256") >/dev/null \
            || die "$tarball does not match its .sha256"
    fi
else
    need curl
    tag=${MALLEUS_VERSION:-}
    if [ -z "$tag" ]; then
        # The latest release's page redirects to its tag: no API call, no rate limit.
        tag=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest")
        tag=${tag##*/}
    fi
    case "$tag" in v*) ;; *) tag="v$tag" ;; esac
    name="malleus-${tag#v}-linux-x86_64.tar.xz"
    base="https://github.com/$REPO/releases/download/$tag"
    echo "downloading $name"
    curl -fL --progress-bar -o "$tmp/$name" "$base/$name" || die "no $name in release $tag"
    curl -fsSL -o "$tmp/$name.sha256" "$base/$name.sha256" || die "no checksum for $name in release $tag"
    (cd "$tmp" && sha256sum -c "$name.sha256") >/dev/null || die "$name does not match its published sha256"
    tarball="$tmp/$name"
fi

mkdir "$tmp/x"
tar -xJf "$tarball" -C "$tmp/x"
top=$(ls "$tmp/x")
[ -x "$tmp/x/$top/bin/malleus" ] || die "$tarball is not a Malleus release"
version=${top#malleus-}

# Check the binary loads its libraries before touching what is installed.
if ! out=$("$tmp/x/$top/bin/malleus" --version 2>&1); then
    echo "$out" >&2
    die "the release does not run here (it needs glibc 2.34 and libstdc++, e.g. Ubuntu 22.04 or Fedora 35 and later)"
fi

root="$PREFIX/lib/malleus"
mkdir -p "$root" "$PREFIX/bin"
previous=$(readlink "$root/current" 2>/dev/null || true)
rm -rf "${root:?}/$version"
mv "$tmp/x/$top" "$root/$version"
chmod -R u+rwX,go+rX,go-w "$root/$version"
ln -sfn "$version" "$root/current"
ln -sfn "../lib/malleus/current/bin/malleus" "$PREFIX/bin/malleus"
for d in "$root"/*/; do
    d=$(basename "$d")
    [ "$d" = current ] || [ "$d" = "$version" ] || [ "$d" = "$previous" ] || rm -rf "${root:?}/$d"
done
echo "installed malleus $version in $root/$version"
[ -n "$previous" ] && [ "$previous" != "$version" ] && echo "kept $previous (relink $root/current to roll back)"

case ":$PATH:" in
    *":$PREFIX/bin:"*) ;;
    *) echo "add $PREFIX/bin to your PATH (e.g. in ~/.profile): export PATH=\"$PREFIX/bin:\$PATH\"" ;;
esac
if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
    echo "this user cannot open /dev/kfd: sudo usermod -aG render,video $USER, then log in again"
fi
# Only a unit `malleus service install` wrote runs this binary; a quadlet of the same name runs its image.
unit="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/malleus.service"
if [ -f "$unit" ] && head -1 "$unit" | grep -q '^# Written by `malleus service install`' \
    && systemctl --user is-active --quiet malleus.service 2>/dev/null; then
    echo "malleus.service is running the previous release: systemctl --user restart malleus.service"
else
    echo "next: malleus pull <model>, then malleus service install (or malleus serve)"
fi
