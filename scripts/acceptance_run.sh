#!/usr/bin/env bash
# Приёмочный прогон релиза на тест-контуре `lsb-test` (LSB, релиз 3.7.0).
#
# Зачем обёртка: у приёмки есть три неочевидные тонкости, без которых часть
# проверок молча слепая или ложно-красная (проверено 10.10.2026):
#   1) запускать надо от root — иначе не читается/не пишется БД контура, и
#      проверки `summary_status`, свежести и записи пропускаются или падают;
#   2) в раннер надо примонтировать ту же БД, что у контейнера контура —
#      это абсолютный ХОСТОВЫЙ путь, потому что docker монтирует его на хосте,
#      а не в песочнице; путь берётся из фактического mount'а контейнера
#      (LSBN-D-22), а не из предположения о дереве репозитория;
#   3) каталог release/ (отчёты «до/после» F-11 и ACCEPTANCE.md) вне git, поэтому
#      его монтируют из рабочего дерева ветки dev.
#
# Хуки контура задаются здесь же: глушение слотов (`scripts/slot_gate.sh`),
# рестарт контура и чтение журнала. Без них часть сценариев честно SKIP.
#
# Запуск:  scripts/acceptance_run.sh [доп. аргументы e2e_release32.py]
#
# HOST_ROOT берётся от самого скрипта; LSB_HOST_ROOT переопределяет его,
# когда скрипт запускают не из того дерева, до которого доберётся демон
# (например, из контейнера). Пути в docker-монтированиях резолвит ХОСТ,
# поэтому они должны быть хост-путями.
set -euo pipefail

HOST_ROOT="${LSB_HOST_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

# --- Помощники выбора корня данных (LSBN-D-22) --------------------------------
# Дефект D-1 приёмки 3.9.0: раннер по умолчанию читал копию БД внутри дерева
# репозитория (${HOST_ROOT}/test/data-test), тогда как контур смонтирован с
# абсолютного хостового пути. Прогон молча читал чужую базу (6 заметок вместо
# 186) и выдавал ложный красный. Теперь корень данных берётся из фактического
# mount'а контейнера, а расхождение notes_count с /health останавливает прогон.
#
# ВСЕ ЧИСТЫЕ ФУНКЦИИ НИЖЕ — без docker и без БД: их покрывает
# tests/test_acceptance_runner_data_root.py (без контейнера).

# Выбор корня данных: явный LSB_DATA_ROOT > корень контура > старый дефолт.
# Явное значение задаёт оператор прогона осознанно — оно главнее всего.
select_data_root() {
  local explicit="${1:-}" contour="${2:-}" default_root="${3:-}"
  if [[ -n "$explicit" ]]; then
    printf '%s\n' "$explicit"
  elif [[ -n "$contour" ]]; then
    printf '%s\n' "$contour"
  else
    printf '%s\n' "$default_root"
  fi
}

# notes_count из ответа /health (пусто — поля нет или ответ не пришёл).
health_notes_count() {
  local json="${1:-}" value=""
  value="$(printf '%s' "$json" \
    | grep -o '"notes_count"[[:space:]]*:[[:space:]]*[0-9]\+' \
    | head -n 1 \
    | grep -o '[0-9]\+$' || true)"
  printf '%s\n' "$value"
}

# Решение по сверке /health ↔ подключённая БД: ok | warn | stop.
# Пустое значение с любой стороны = «сверить нечем» → warn, прогон идёт.
notes_count_verdict() {
  local health="${1:-}" db="${2:-}"
  if [[ -z "$health" || -z "$db" ]]; then
    printf 'warn\n'
  elif [[ "$health" == "$db" ]]; then
    printf 'ok\n'
  else
    printf 'stop\n'
  fi
}

# Живых заметок в БД (deleted_at IS NULL) — то же самое считает /health
# (app/services/notes.py). Пусто на любой ошибке (нет файла/нет прав) —
# сверка тогда «warn», прогон не роняем.
db_live_notes_count() {
  local db_file="${1:-}"
  if [[ ! -f "$db_file" ]]; then
    printf '\n'
    return 0
  fi
  python3 - "$db_file" <<'PY' 2>/dev/null || printf '\n'
import os
import shutil
import sqlite3
import sys
import tempfile

QUERY = "SELECT COUNT(*) FROM notes WHERE deleted_at IS NULL"


def count_readonly(path):
    conn = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
    try:
        return conn.execute(QUERY).fetchone()[0]
    finally:
        conn.close()


def count_via_copy(path):
    """WAL-БД в каталоге без прав на запись не читается напрямую — читаем копию."""
    tmp_dir = tempfile.mkdtemp(prefix="lsb-accept-db-")
    try:
        copy = os.path.join(tmp_dir, "notes.db")
        shutil.copyfile(path, copy)
        wal = path + "-wal"
        if os.path.exists(wal):
            shutil.copyfile(wal, copy + "-wal")
        conn = sqlite3.connect(copy)
        try:
            return conn.execute(QUERY).fetchone()[0]
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


try:
    path = sys.argv[1]
    try:
        print(count_readonly(path))
    except Exception:
        print(count_via_copy(path))
except Exception:
    print("")
PY
}

# Корень данных контура: фактический mount контейнера lsb-test на /data.
# Запасной путь — DB_PATH из окружения контейнера (берём каталог данных).
resolve_contour_data_root() {
  local mount_src="" db_path=""
  mount_src="$(docker inspect lsb-test \
    --format '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Source}}{{end}}{{end}}' \
    2>/dev/null | head -n 1 || true)"
  if [[ -n "$mount_src" ]]; then
    printf '%s\n' "$mount_src"
    return 0
  fi
  db_path="$(docker exec lsb-test printenv DB_PATH 2>/dev/null | head -n 1 || true)"
  case "$db_path" in
    */*)
      printf '%s\n' "${db_path%/*}"
      return 0
      ;;
  esac
  printf ''
}

# Громкая сверка /health ↔ подключённая БД. Расхождение = стоп (exit 1),
# недоступный /health или недоступная БД = предупреждение, прогон идёт.
check_contour_data_root() {
  local data_root="${1:-}" contour_root="${2:-}"
  local health_json="" health_count="" db_count="" verdict=""
  health_json="$(curl -s --max-time 5 \
    "${LSB_ACCEPTANCE_HEALTH_URL:-http://127.0.0.1:8081/health}" 2>/dev/null || true)"
  health_count="$(health_notes_count "$health_json")"
  db_count="$(db_live_notes_count "${data_root}/notes.db")"
  verdict="$(notes_count_verdict "$health_count" "$db_count")"
  case "$verdict" in
    ok)
      printf 'ok: /health notes_count=%s совпадает с числом живых заметок в БД (%s)\n' \
        "$health_count" "${data_root}/notes.db" >&2
      ;;
    warn)
      printf 'warning: сверка notes_count не удалась (/health=%s, БД=%s) — прогон продолжается\n' \
        "${health_count:-нет}" "${db_count:-нет}" >&2
      ;;
    stop)
      printf 'FAIL: расхождение notes_count — /health=%s, живых заметок в БД=%s\n' \
        "$health_count" "$db_count" >&2
      printf '      корень данных прогона: %s\n' "$data_root" >&2
      printf '      корень данных контура: %s\n' "${contour_root:-не определён}" >&2
      printf '      проверьте LSB_DATA_ROOT: прогон остановлен, чтобы не читать чужую БД\n' >&2
      return 1
      ;;
  esac
  return 0
}

# Режим библиотеки: только определения функций (юнит-тест, без контейнера).
if [[ "${LSB_ACCEPTANCE_LIB_ONLY:-0}" == "1" ]]; then
  return 0 2>/dev/null || exit 0
fi

# Данные контура живут на хосте ОТДЕЛЬНО от рабочей копии (docker-compose.test.yml
# монтирует абсолютные хост-пути). Корень данных по умолчанию — фактический
# mount контейнера lsb-test; LSB_DATA_ROOT переопределяет его осознанно.
# (живой прогон 14.11.2026: с одним HOST_ROOT проверки по БД читали чужую базу и
# краснели ложно — vector_status «0 из 1», возраст старейшей задачи рос).
CONTOUR_DATA_ROOT="$(resolve_contour_data_root)"
DATA_ROOT="$(select_data_root "${LSB_DATA_ROOT:-}" "$CONTOUR_DATA_ROOT" "${HOST_ROOT}/test/data-test")"
printf 'data root: %s (корень контура: %s)\n' \
  "$DATA_ROOT" "${CONTOUR_DATA_ROOT:-не определён}" >&2
if ! check_contour_data_root "$DATA_ROOT" "$CONTOUR_DATA_ROOT"; then
  exit 1
fi
ENV_FILE="$(mktemp)"
trap 'rm -f "$ENV_FILE"' EXIT

# Токен контура берём из самого контейнера и НИКОГДА не печатаем.
docker exec lsb-test env | grep -E '^(MCP_AUTH_TOKEN|MCP_)=' > "$ENV_FILE"

# Заглушки-провайдеры ветвей отказа (сценарии 3/4/8/9): те самые хуки, без
# которых эти сценарии честно SKIP. Работает пара `scripts/slot_fake.sh` +
# `scripts/fake_slot.py`: `on <mode> [slot ...]` пересобирает контур с env ветви
# (слот смотрит на http://lsb-fake:8080), `off` возвращает штатный compose.
# Выключатель — LSB_FAKE_HOOKS=0 (тогда набор хуков не подставляется вовсе).
# ВНИМАНИЕ: хуку нужен `docker compose` внутри раннера — плагин compose
# монтируется ниже отдельной строкой (простого `docker restart` не хватает:
# env вшивается при СОЗДАНИИ контейнера, контур пересобирается).
FAKE_HOOKS=()
if [[ "${LSB_FAKE_HOOKS:-1}" != "0" ]]; then
  # The targets of the hooks are OPERATION names (`summarize`, `judge`, ...):
  # the hooks accept the legacy slot names too, but in the `operation` mode the
  # env of a slot group does not act — only the env of the operation does.
  # `LSB_AUTH_SLOT` is the logical SLOT GROUP: the runner puts the name of the
  # mode in its place (the group in `legacy`, the operation in `operation`).
  FAKE_HOOKS=(
    -e "LSB_SLOT_AUTH_CMD=scripts/slot_fake.sh on auth"
    -e "LSB_SLOT_AUTH_FIX_CMD=scripts/slot_fake.sh on ok"
    -e "LSB_AUTH_SLOT=summary"
    -e "LSB_JUDGE_OFFCONTRACT_CMD=scripts/slot_fake.sh on offcontract judge"
    -e "LSB_JUDGE_OFFCONTRACT_FIX_CMD=scripts/slot_fake.sh off"
    -e "LSB_BUDGET_BREAK_CMD=scripts/slot_fake.sh on empty-length summarize judge"
    -e "LSB_BUDGET_FIX_CMD=scripts/slot_fake.sh on ok summarize judge"
    -e "LSB_DECISION_ON_CMD=scripts/slot_fake.sh on decision-ok"
    -e "LSB_DECISION_UNSUPPORTED_CMD=scripts/slot_fake.sh on decision-unsupported"
    -e "LSB_DECISION_OFF_CMD=scripts/slot_fake.sh on decision-unavailable"
    -e "LSB_DECISION_LOW_CONFIDENCE_CMD=scripts/slot_fake.sh on decision-low-confidence"
    -e "LSB_DECISION_RESTORE_CMD=scripts/slot_fake.sh off"
    -e "SLOT_FAKE_PROJECT_DIR=/w"
  )
fi

# Предполётная гигиена контура: снять остатки ветвей отказа от ПРЕДЫДУЩЕГО
# (прерванного) прогона — заглушку `lsb-fake`, её env в слотах и глушёные прокси.
# Иначе ветвь читается ложной краснотой: живой прогон 10.10.2026 — прогон,
# убитый в ветви 8 (`slot_fake.sh on empty-length summary judge`), оставил слот
# `judge` на заглушке; следующая приёмка глушила `slot_gate.sh off judge` прокси,
# к которому контур не ходил, заглушка отвечала судье «не дубль», работа
# завершалась за секунды — и очередь честно показывала пустоту (два ложных FAIL
# ветви №39). На здоровом контуре это no-op: `docker compose up -d second-brain`
# без изменений env контейнер не пересоздаёт, а остановленной заглушки нет.
# Контур пересобирается ДО старта раннера приёмки — проверок это не задевает.
docker run --rm --user root --network lsb-test_default \
  -v "${HOST_ROOT}/test:/w" \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v /usr/bin/docker:/usr/local/bin/docker \
  -v /usr/libexec/docker/cli-plugins:/usr/libexec/docker/cli-plugins:ro \
  -w /w --entrypoint sh llm-second-brain:test -c \
  'scripts/slot_fake.sh off; scripts/slot_gate.sh on all' \
  || echo "note: the pre-flight contour hygiene failed — the outage branches may read a stale fake-slot env" >&2

# Окно чтения журнала (LSB_LOGS_CMD): пересборка контура хуками сценариев 3/4/8/9
# УДАЛЯЕТ прежний контейнер, поэтому 15 минут иногда не покрывают нужные события
# (живой прогон 10.10.2026: ветка 401 прочла 164 строки и не нашла `slot_resumed`).
# 2 часа с запасом покрывают один приёмочный прогон целиком.
docker run --rm --user root --network lsb-test_default \
  -v "${HOST_ROOT}/test:/w" \
  -v "${HOST_ROOT}/dev/release:/w/release" \
  -v "${DATA_ROOT}:/data" \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v /usr/bin/docker:/usr/local/bin/docker \
  -v /usr/libexec/docker/cli-plugins:/usr/libexec/docker/cli-plugins:ro \
  -w /w --env-file "$ENV_FILE" \
  "${FAKE_HOOKS[@]+"${FAKE_HOOKS[@]}"}" \
  -e LSB_SLOT_OFF_CMD="scripts/slot_gate.sh off" \
  -e LSB_SLOT_ON_CMD="scripts/slot_gate.sh on" \
  -e LSB_RESTART_CMD="docker restart lsb-test" \
  -e LSB_LOGS_CMD="docker logs --since 2h lsb-test" \
  -e LSB_CONTAINER="lsb-test" \
  -e LSB_HOST_ROOT="${HOST_ROOT}/test" \
  -e E2E_WAIT_SEC="${LSB_E2E_WAIT_SEC:-120}" \
  llm-second-brain:test python scripts/e2e_release32.py \
  --base-url http://lsb-test:8080 "$@"
