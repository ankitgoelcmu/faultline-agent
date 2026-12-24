#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
case ${1:-replay} in
 replay) rev=033bf082f48e4a3c6a1256208e93cf2ce9c3bb6f ;;
 smoke|full) rev=768f3d8fe8528b4f32a5096f9ed008ae50f48ead ;;
 *) echo "use replay, smoke or full" >&2; exit 2 ;;
esac
mode=${1:-replay}
mkdir "$mode"
cd "$mode"
fetch() {
    git init -q "$1"
    git -C "$1" remote add origin "$2"
    git -C "$1" fetch -q --depth=1 --filter=blob:none origin "$3"
    if [[ $1 == bench ]]; then
        git -C "$1" sparse-checkout set src data/tau2/domains data/tau2/benchmarks data/tau2/task_subsets data/tau2/judge_catalog tests docs
    fi
    git -C "$1" checkout -q --detach FETCH_HEAD
    test "$(git -C "$1" rev-parse HEAD)" = "$3"
}
fetch plugin "${PLUGIN_REPO:-https://github.com/ankitgoelcmu/tau2-faults.git}" ce715c35cfaaf1efb8f05056f498129e3cced0c6
fetch bench "${BENCH_REPO:-https://github.com/sierra-research/tau2-bench.git}" "$rev"
if [[ $mode != replay ]]; then
    git -C bench apply "$root/patches/tau2-bench.patch"
fi
uv venv --python 3.12.13 env
py=$PWD/env/bin/python
uv pip install --python "$py" --require-hashes --only-binary :all: -r "$root/requirements.lock"
uv pip install --python "$py" --no-build-isolation --no-deps -e bench
uv pip check --python "$py"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 LITELLM_LOCAL_MODEL_COST_MAP=True TAU2_DATA_DIR="$PWD/bench/data"
"$py" "$root/provenance.py" "$rev" "$(uv --version)"
if [[ $mode == replay ]]; then
    "$py" "$root/cases.py"
    "$py" plugin/examples/quickstart.py | tee quickstart.txt
    "$py" plugin/tests/test_replay.py | tee tests.txt
    "$py" "$root/check_replay.py"
else
    "$py" "$root/compare.py" "$mode"
fi
"$py" -B "$root/audit.py" --fresh "$mode" "$PWD"
