#!/bin/bash
MODELSCOPE_CACHE_DIR_IN_CONTAINER=/modelscope_cache
CODE_DIR=$PWD
CODE_DIR_IN_CONTAINER=/Maas-lib
echo "$USER"
gpus='0,1 2,3 4,5 6,7'
cpu_sets='0-15 16-31 32-47 48-63'
cpu_sets_arr=($cpu_sets)
is_get_file_lock=false
CI_COMMAND=${CI_COMMAND:-bash .dev_scripts/ci_container_test.sh python tests/run.py --parallel 2 --run_config tests/run_config.yaml}
echo "ci command: $CI_COMMAND"
echo "Using docker image: $IMAGE_NAME:$IMAGE_VERSION"
PR_CHANGED_FILES="${PR_CHANGED_FILES:-}"
echo "PR modified files: $PR_CHANGED_FILES"
PR_CHANGED_FILES=${PR_CHANGED_FILES//[ ]/#}
echo "PR_CHANGED_FILES: $PR_CHANGED_FILES"

LOG_DIR=/home/admin/ci_logs
mkdir -p $LOG_DIR

idx=0
sleep 65
gpu_indices=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits) || exit 1
for gpu in $gpus
do
  if ! grep -qx "${gpu%,*}" <<< "$gpu_indices" || ! grep -qx "${gpu#*,}" <<< "$gpu_indices"; then
    idx=$((idx+1))
    continue
  fi
  exec {lock_fd}>"/tmp/gpu$gpu" || exit 1
  flock -n "$lock_fd" || { echo "WARN: gpu $gpu is in use!" >&2; idx=$((idx+1)); continue; }
  # A cancelled runner may have released its lock while Docker is still running.
  active=$(docker ps -q --filter "label=modelscope.ci.slot=$idx") || exit 1
  legacy=$(docker ps -q --filter "name=^/modelscope-ci-$idx$") || exit 1
  if [ -n "$active$legacy" ]; then
    exec {lock_fd}>&-
    idx=$((idx+1))
    continue
  fi
  echo "get gpu lock $gpu"

  is_get_file_lock=true

  LOG_FILE="$LOG_DIR/ci_test_$(date +%Y%m%d_%H%M%S)_gpu${gpu//,/_}.log"
  echo "Log file: $LOG_FILE"

  docker pull "${IMAGE_NAME}:${IMAGE_VERSION}" || exit 1
  debug_args=()
  if [ "$MODELSCOPE_SDK_DEBUG" == "True" ]; then
    debug_args=(-e MODELSCOPE_SDK_DEBUG=True)
  fi
  # Docker assigns a unique name. The slot lock, not the name, owns the GPUs.
  docker run --rm --label "modelscope.ci.slot=$idx" "${debug_args[@]}" --shm-size=16gb \
              --cpuset-cpus=${cpu_sets_arr[$idx]} \
              --gpus='"'"device=$gpu"'"' \
              -v $CODE_DIR:$CODE_DIR_IN_CONTAINER \
              -v $MODELSCOPE_CACHE:$MODELSCOPE_CACHE_DIR_IN_CONTAINER \
              -v $MODELSCOPE_HOME_CACHE/$idx:/root \
              -v /home/admin/pre-commit:/home/admin/pre-commit \
              -e CI_TEST=True \
              -e TEST_LEVEL=$TEST_LEVEL \
              -e MODELSCOPE_CACHE=$MODELSCOPE_CACHE_DIR_IN_CONTAINER \
              -e MODELSCOPE_DOMAIN=$MODELSCOPE_DOMAIN \
              -e HUB_DATASET_ENDPOINT=$HUB_DATASET_ENDPOINT \
              -e TEST_ACCESS_TOKEN_CITEST=$TEST_ACCESS_TOKEN_CITEST \
              -e MODELSCOPE_ENVIRONMENT='ci' \
              -e TEST_UPLOAD_MS_TOKEN=$TEST_UPLOAD_MS_TOKEN \
              -e MODEL_TAG_URL=$MODEL_TAG_URL \
              -e PR_CHANGED_FILES=$PR_CHANGED_FILES \
              --workdir=$CODE_DIR_IN_CONTAINER \
              ${IMAGE_NAME}:${IMAGE_VERSION} \
              $CI_COMMAND 2>&1 | tee "$LOG_FILE"

  DOCKER_EXIT_CODE=${PIPESTATUS[0]}
  if [ $DOCKER_EXIT_CODE -ne 0 ]; then
    echo "Running test case failed, please check the log: $LOG_FILE"
    exit 1
  fi

  echo "Test completed successfully. Log saved to: $LOG_FILE"
  break
done

if [ "$is_get_file_lock" = false ] ; then
    echo 'No free GPU!'
    exit 1
fi
