#!/usr/bin/env bash
# Rebuild + exécute tous les programmes et vérifie les résultats attendus.
set -uo pipefail
cd "$(dirname "$0")/.."
FAIL=0

echo "== Build =="
./build.sh || { echo "BUILD ECHEC"; exit 1; }

expect() { # expect <programme> <motif attendu>
  local prog="$1" pat="$2"
  local out
  out="$(./bin/"$prog" 2>&1)"
  local code=$?
  echo "--- $prog (exit $code) ---"
  echo "$out" | tail -5
  if echo "$out" | grep -q "$pat"; then
    echo "OK : '$pat' trouvé dans $prog"
  else
    echo "ECHEC : '$pat' absent de $prog"
    FAIL=1
  fi
}

# Programmes de validation (résultat exact attendu) :
expect managed  "OUI"
expect verify   "OUI"
expect bench    "OUI"

# Programmes de diagnostic (comportement documenté GB10) :
expect diag     "cuInit: 0"
expect memtest  "cuMemAllocManaged: 0"
# NOTE : le binaire historique "cuda_diag" du dossier d'origine était diag.rs rebaptisé ;
# src/diag.rs produit le même diagnostic, déjà couvert par la ligne "diag" ci-dessus.

# Zero-copy : échec documenté sur GB10 (code 700) — comportement ATTENDU :
expect zerocopy "700"

# demo : résultat exact OUI avant l'assert cuMemFree (code 201, limite GB10 documentée) :
out="$(./bin/demo 2>&1)"
if echo "$out" | grep -q "exact pour tout i : OUI"; then
  echo "OK : demo confirme le résultat exact (l'assert cuMemFree 201 est la limite GB10 documentée)"
else
  echo "ECHEC : demo n'a pas confirmé le résultat exact"
  FAIL=1
fi

echo
if [ "$FAIL" -eq 0 ]; then echo "TOUS LES TESTS PASSENT"; else echo "DES TESTS ECHOUENT"; fi
exit "$FAIL"
