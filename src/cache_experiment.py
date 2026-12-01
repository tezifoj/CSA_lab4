"""
Эксперимент: влияние числа строк кеша на производительность

Скрипт берёт все golden-тесты из папки tests (программа + ввод), транслирует каждую программу
и прогоняет её на модели с разным числом строк кеша: 0 (без кеша), 1, 2, 4, ... до размера
памяти данных (65536 строк - предел: каждое слово получает свою строку, остаются только
обязательные промахи при первом чтении). Результат - markdown-таблицы для README.

Запуск:
    python src/cache_experiment.py                         # все тесты, таблицы в stdout
    python src/cache_experiment.py -k sort -k collatz      # только тесты, в имени которых есть подстрока
    python src/cache_experiment.py --lines 0 4 16 64       # свой набор размеров кеша
    python src/cache_experiment.py --out cache_report.md
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from isa import DATA_MEM_WORDS
from machine import Machine, parse_schedule
from translator import DEFAULT_STDLIB, translate

TESTS_DIR = Path(__file__).resolve().parent.parent / "tests"
DEFAULT_LIMIT = 10_000_000
# тесты, которые отличаются от другого теста только настройкой кеша - не дублируем
SKIP = {"linear_filter_no_cache"}


def default_lines() -> list[int]:
    """0, 1, 2, 4, ..., DATA_MEM_WORDS"""
    lines = [0]
    n = 1
    while n <= DATA_MEM_WORDS:
        lines.append(n)
        n *= 2
    return lines


@dataclass
class Run:
    lines: int
    ticks: int
    instructions: int
    hits: int
    misses: int
    output: str
    reason: str


def run_program(case: dict[str, Any], stdlib: str, lines_list: list[int], limit: int) -> list[Run]:
    program = translate(case["in_source"], stdlib)
    code, data = program.code_bytes(), program.data_bytes()
    runs: list[Run] = []
    for lines in lines_list:
        schedule = parse_schedule(case.get("in_input", "[]"))
        result = Machine(code, data, schedule, log=None, cache_lines=lines).run(limit)
        runs.append(
            Run(
                lines=lines,
                ticks=result.ticks,
                instructions=result.instructions,
                hits=result.read_hits,
                misses=result.read_misses,
                output=result.output,
                reason=result.reason,
            )
        )
    return runs


def _pct(value: float) -> str:
    return f"{value:.1f} %".replace(".", ",")


def saturation(runs: list[Run]) -> Run | None:
    """Наименьший кеш, после которого число промахов уже не уменьшается (предел)"""
    cached = [r for r in runs if r.lines > 0]
    if not cached:
        return None
    best = min(r.misses for r in cached)
    return next(r for r in cached if r.misses == best)


def table(name: str, runs: list[Run]) -> str:
    base = next((r for r in runs if r.lines == 0), runs[0])
    sat = saturation(runs)
    output = base.output.strip().replace("\n", " / ")
    rows = [f"#### {name}", "", f"Команд: {base.instructions}, вывод: `{output}`", ""]
    for r in runs:
        if r.output != base.output:
            other = r.output.strip().replace("\n", " / ")
            rows += [f"Внимание: при {r.lines} строках вывод другой: `{other}`.", ""]
            break
    rows += [
        "| Строк кеша | Такты | Попадания | Промахи | Доля попаданий | Ускорение |",
        "|---|---|---|---|---|---|",
    ]
    shown = runs if sat is None else [r for r in runs if r.lines <= sat.lines]
    if shown[-1] is not runs[-1]:
        shown += [runs[-1]]  # после предела строки одинаковые - показываем только последнюю
    for r in shown:
        reads = r.hits + r.misses
        hit_rate = _pct(100 * r.hits / reads) if reads else "—"
        speedup = "—" if r.lines == 0 else _pct(100 * (base.ticks - r.ticks) / base.ticks)
        label = "0 (без кеша)" if r.lines == 0 else str(r.lines)
        if sat is not None and r.lines > sat.lines:
            label = f"... {r.lines}"
        rows.append(f"| {label} | {r.ticks} | {r.hits} | {r.misses} | {hit_rate} | {speedup} |")
    if sat is not None:
        gain = _pct(100 * (base.ticks - sat.ticks) / base.ticks)
        rows += [
            "",
            (
                f"Предел достигается при {sat.lines} строках: дальше промахи ({sat.misses}) только обязательные, "
                f"ускорение {gain}."
            ),
        ]
    return "\n".join(rows) + "\n"


def summary(results: dict[str, list[Run]]) -> str:
    """Сводная таблица: ускорение каждой программы при каждом размере кеша"""
    all_lines = [r.lines for r in next(iter(results.values())) if r.lines > 0]
    limits = [sat.lines for sat in map(saturation, results.values()) if sat is not None]
    # столбцы до самого позднего предела и последний размер: дальше всё одинаково
    lines_list = [n for n in all_lines if n <= max(limits, default=all_lines[-1])]
    if lines_list[-1] != all_lines[-1]:
        lines_list.append(all_lines[-1])
    head = "| Программа | " + " | ".join(str(n) for n in lines_list) + " | Предел |"
    sep = "|---" * (len(lines_list) + 2) + "|"
    rows = ["#### Сводка: ускорение относительно работы без кеша", "", head, sep]
    for name, runs in results.items():
        base = next(r for r in runs if r.lines == 0)
        cells = [_pct(100 * (base.ticks - r.ticks) / base.ticks) for r in runs if r.lines in lines_list]
        sat = saturation(runs)
        rows.append(f"| {name} | " + " | ".join(cells) + f" | {sat.lines if sat else '—'} |")
    return "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Влияние числа строк кеша на производительность")
    parser.add_argument("-k", action="append", default=[], help="подстрока имени теста (можно несколько)")
    parser.add_argument("--lines", type=int, nargs="+", help="размеры кеша (по умолчанию 0, 1, 2, 4, ..., 65536)")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="максимум тактов на один прогон")
    parser.add_argument("--out", help="записать отчёт в файл вместо stdout")
    args = parser.parse_args(argv)

    lines_list = sorted(set(args.lines)) if args.lines else default_lines()
    if 0 not in lines_list:
        lines_list.insert(0, 0)  # без кеша нужен как точка отсчёта
    stdlib = DEFAULT_STDLIB.read_text(encoding="utf-8")

    results: dict[str, list[Run]] = {}
    for path in sorted(TESTS_DIR.glob("*.yml")):
        name = path.stem
        if name in SKIP or (args.k and not any(k in name for k in args.k)):
            continue
        sys.stderr.write(f"{name}...\n")
        case = yaml.safe_load(path.read_text(encoding="utf-8"))
        results[name] = run_program(case, stdlib, lines_list, args.limit)

    if not results:
        sys.stderr.write("нет подходящих тестов\n")
        return 1

    header = (
        "# Отчёт: влияние числа строк кеша на производительность\n\n"
        "Сгенерирован скриптом [src/cache_experiment.py](../src/cache_experiment.py): "
        "`python src/cache_experiment.py --out resources/cache_report.md`.\n\n"
    )
    report = header + summary(results) + "\n" + "\n".join(table(name, runs) for name, runs in results.items())
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
