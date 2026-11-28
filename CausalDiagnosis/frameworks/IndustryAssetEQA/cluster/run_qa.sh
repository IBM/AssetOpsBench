#!/bin/bash
# RUN_AFTER_SERVE entry for an explicitly selected development question set.
# The serving job supplies its endpoint and key. The caller supplies the data,
# question IDs, step cap and output path. No model is downloaded by this script.
set -euo pipefail
source "${HPC_DIR:?submit through the shared serving job}/env.sh"
fork_python
cd "$FORK"
: "${BASE_URL:?the serving job must supply BASE_URL}"
: "${API_KEY:?the serving job must supply API_KEY}"
: "${SERVED_NAME:?the serving job must name the model}"
: "${QA_FACTS:?set QA_FACTS to the prepared facts file}"
: "${QA_QUESTIONS:?set QA_QUESTIONS to the descriptive question file}"
: "${QA_IDS_FILE:?set QA_IDS_FILE to the selected development question IDs}"
: "${QA_MAX_STEPS:?set the step cap of each episode explicitly}"
: "${QA_OUT:?set QA_OUT to a new run folder}"
args=()
while IFS= read -r qa_id || [ -n "$qa_id" ]; do
  qa_id=${qa_id%$'\r'}
  [ -z "$qa_id" ] || args+=(--qa-id "$qa_id")
done < "$QA_IDS_FILE"
[ "${#args[@]}" -gt 0 ] || { echo "no question IDs were selected" >&2; exit 2; }
python -m CausalDiagnosis industryasseteqa qa run \
  --facts "$QA_FACTS" --qa "$QA_QUESTIONS" "${args[@]}" \
  --model "$SERVED_NAME" --base-url "$BASE_URL" \
  --max-steps "$QA_MAX_STEPS" --out "$QA_OUT"
