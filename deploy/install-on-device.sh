#!/bin/sh
# install-on-device.sh - install h713-map on the projector (Debian 13) from a copied source tree.
#
#   scp -r h713-map root@192.168.4.1:/tmp/ && ssh root@192.168.4.1 sh /tmp/h713-map/deploy/install-on-device.sh
#
# Installs:
#   /opt/h713-map/h713map/               the package (replaced as a whole on every install)
#   /usr/local/bin/h713-map              wrapper: PYTHONPATH=/opt/h713-map exec python3 -m h713map "$@"
#   /etc/systemd/system/h713-map.service the mapping mode (not enabled: `systemctl start h713-map`)
#   /var/lib/h713-map/scene.json         a default scene (one full-frame test grid), kept if it exists
#   /var/lib/h713-map/media/             uploads from the web editor
#   /etc/h713/h713-map.env               editor password (H713_MAP_PASSWORD=), created empty, kept if it exists
# Uses Debian's python3, python3-numpy and python3-opencv (checked, not installed: no network on the AP).
#
# ROOT=/some/dir installs into a tree instead of / (for tests; no systemctl, no checks of the running system).
set -eu

ROOT=${ROOT:-}
SRC=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python3}

say() { printf '%s\n' "$*"; }
die() { printf 'install-on-device: %s\n' "$*" >&2; exit 1; }

[ -f "$SRC/h713map/__init__.py" ] && [ -f "$SRC/h713map/webui/index.html" ] && [ -f "$SRC/systemd/h713-map.service" ] \
	|| die "run me from an h713-map source tree ($SRC has no h713map/ or systemd/)"
if [ -z "$ROOT" ]; then
	[ "$(id -u)" = 0 ] || die "needs root"
	command -v "$PY" >/dev/null || die "no $PY (apt install python3)"
	"$PY" -c 'import numpy, cv2' 2>/dev/null \
		|| die "python3 cannot import numpy and cv2 (apt install python3-numpy python3-opencv)"
	"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || die "python3 >= 3.11 needed"
fi

# 1. the package: into a new directory, then swapped in (a running h713-map keeps its old files open)
mkdir -p "$ROOT/opt/h713-map"
STAGE="$ROOT/opt/h713-map/.h713map.new"
rm -rf "$STAGE"
mkdir -p "$STAGE/webui"
for f in "$SRC"/h713map/*.py; do install -m 0644 "$f" "$STAGE/"; done
for f in "$SRC"/h713map/webui/*; do install -m 0644 "$f" "$STAGE/webui/"; done
rm -rf "$ROOT/opt/h713-map/h713map.old"
[ -d "$ROOT/opt/h713-map/h713map" ] && mv "$ROOT/opt/h713-map/h713map" "$ROOT/opt/h713-map/h713map.old"
mv "$STAGE" "$ROOT/opt/h713-map/h713map"
rm -rf "$ROOT/opt/h713-map/h713map.old"
say "package   -> /opt/h713-map/h713map ($(find "$ROOT/opt/h713-map/h713map" -type f | wc -l) files)"

# 2. the command
mkdir -p "$ROOT/usr/local/bin"
cat > "$ROOT/usr/local/bin/h713-map.new" <<'EOF'
#!/bin/sh
# h713-map (installed by h713-map/deploy/install-on-device.sh)
PYTHONPATH=/opt/h713-map${PYTHONPATH:+:$PYTHONPATH} exec python3 -m h713map "$@"
EOF
chmod 0755 "$ROOT/usr/local/bin/h713-map.new"
mv "$ROOT/usr/local/bin/h713-map.new" "$ROOT/usr/local/bin/h713-map"
say "command   -> /usr/local/bin/h713-map"

# 3. the unit
mkdir -p "$ROOT/etc/systemd/system"
install -m 0644 "$SRC/systemd/h713-map.service" "$ROOT/etc/systemd/system/h713-map.service"
say "unit      -> /etc/systemd/system/h713-map.service (not enabled)"

# 4. state: default scene, media dir, password file
mkdir -p "$ROOT/var/lib/h713-map/media" "$ROOT/etc/h713"
SCENE="$ROOT/var/lib/h713-map/scene.json"
if [ ! -f "$SCENE" ]; then
	PYTHONPATH="$ROOT/opt/h713-map" "$PY" -m h713map scene new "$SCENE"
	PYTHONPATH="$ROOT/opt/h713-map" "$PY" -m h713map scene add-surface "$SCENE" --name screen \
		--corners "0,0 1919,0 1919,1079 0,1079" --content grid:8 --feather 0 >/dev/null
	say "scene     -> /var/lib/h713-map/scene.json (new: one full-frame test grid)"
else
	PYTHONPATH="$ROOT/opt/h713-map" "$PY" -m h713map scene list "$SCENE" >/dev/null \
		|| say "WARNING: the existing /var/lib/h713-map/scene.json does not load with this version"
	say "scene     -> /var/lib/h713-map/scene.json (kept)"
fi
ENVF="$ROOT/etc/h713/h713-map.env"
if [ ! -f "$ENVF" ]; then
	cat > "$ENVF" <<'EOF'
# h713-map.service: password of the web editor (port 8090). The projector's Wi-Fi password is public,
# so anyone on the AP can reach the editor while this is empty. Any user name works in the browser.
H713_MAP_PASSWORD=
EOF
	chmod 0600 "$ENVF"
	say "password  -> /etc/h713/h713-map.env (empty: no password; edit it)"
fi

if [ -z "$ROOT" ]; then
	systemctl daemon-reload
	say ""
	say "Start mapping mode:  systemctl start h713-map    (the normal picture comes back with: systemctl stop h713-map)"
	say "Editor:              http://192.168.4.1:8090/ (projector Wi-Fi), log: journalctl -fu h713-map"
	if systemctl is-active --quiet h713-map; then
		say "h713-map is running the old version: systemctl restart h713-map"
	fi
fi
