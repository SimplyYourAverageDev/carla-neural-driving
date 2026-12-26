# source this before running anything: LEAD venv + CARLA/leaderboard/LEAD on the path
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
L=/root/lead/3rd_party/leaderboard/standard
export PYTHONPATH=$HERE:$L/leaderboard:$L/scenario_runner:/root/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla:/root/lead/src
export LEAD_RUNTIME_TYPE_CHECKING=false   # LEAD's jaxtyping/beartype import hook costs ~ms per call
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_root
source /root/lead_env/bin/activate
