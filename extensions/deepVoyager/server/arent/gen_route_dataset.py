# arent/gen_route_dataset.py — генерация датасета со скиллом «проложить маршрут»
#
# Цель: научить модель NAVIGATE по заранее вычисленному маршруту (~).
# Скилл технический — модель НЕ выбирает его, но видит ~ на grid и понимает
# что нужно двигаться в сторону маркеров к врагу.
#
# Использование:
#   cd server
#   arent/.venv/Scripts/python.exe arent/gen_route_dataset.py --count 400 --seed 7
#   arent/.venv/Scripts/python.exe arent/train.py --dataset bc --name route_v1 --warm latest
#
# Что делает скрипт:
#   1. Проверяет что ~ добавлен в GRID_LETTERS (spec.py)
#   2. Включает режим buildRoute=1 при генерации каждого примера
#   3. Сохраняет в arent/data/samples/route_<timestamp>.jsonl
#   4. Печатает статистику: сколько примеров с путём / без

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

# Добавляем сервер в путь
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from arent import dataset, paths, spec, spec5
from arent.dataset import generate
from arent.teachers import DEFAULT_TEACHER


def check_grid_letters():
    """Проверяет что ~ есть в GRID_LETTERS."""
    if "~" not in spec.GRID_LETTERS:
        raise RuntimeError(
            f"GRID_LETTERS не содержит '~': {spec.GRID_LETTERS}\n"
            "Добавьте ~: 6.0 в spec.GRID_LETTERS before running this script."
        )
    print(f"OK: GRID_LETTERS={spec.GRID_LETTERS}")


def generate_with_route(count: int, seed: int, schema: int = spec5.SCHEMA,
                        scenarios: int = 0, per_src: int = 4, rounds_max: int = 3,
                        include_arenas: bool = True, use_live: bool = True):
    """Генерирует датасет с buildRoute=1 для всех образцов.

    scenarios > 0 — добавить независимые сгенерированные сцены (in-process);
    без них датасет зависит от живых снимков data/payloads, которых может не быть.
    """
    
    print(f"\nГенерация до {count} примеров со скиллом 'проложить маршрут'...")
    print(f"Seed: {seed}, учитель: {DEFAULT_TEACHER}, schema: {schema}, "
          f"scenarios: {scenarios}, per_src: {per_src}, rounds_max: {rounds_max}")

    pool = manifest = None
    if scenarios > 0:
        pool, manifest = dataset.scenario_sources(scenarios, seed)
        print(f"Независимых сцен: {len(pool)}")

    samples, stats = generate(
        count=count,
        seed=seed,
        per_src=per_src,
        rounds_max=rounds_max,
        teacher=DEFAULT_TEACHER,
        scenario_pool=pool,
        scenario_manifest=manifest,
        include_arenas=include_arenas,
        use_live=use_live,
        schema=schema,
        build_route=True,
    )
    
    # Статистика: считаем примеры где в grid есть '~' (код 6.0)
    with_route = 0
    for s in samples:
        state = s.get("state", [])
        # Grid features — последние 121 значение (11x11 патч)
        grid_part = state[-121:] if len(state) >= 121 else []
        if 6.0 in grid_part:  # код символа '~'
            with_route += 1
    total = len(samples)
    
    print(f"\nСгенерировано: {total} примеров")
    print(f"  Из них с маршрутом (~): {with_route} ({with_route*100//max(total,1)}%)")
    skip_total = sum(stats.get("skip", {}).values())
    print(f"  Пропущено: {skip_total}")
    
    return samples, stats


def save_samples(samples, stats, schema):
    """Сохраняет выборку в samples/ и пишет метаданные."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    name = f"route_s{schema}_{ts}"
    path = os.path.join(paths.samples_dir(), f"{name}.jsonl")
    os.makedirs(paths.samples_dir(), exist_ok=True)
    
    with open(path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
    
    # Метаданные
    meta_path = path + ".meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": ts,
            "count": len(samples),
            "seed": 7,
            "teacher": DEFAULT_TEACHER,
            "schema": schema,
            "stats": stats,
            "note": "Dataset generated with buildRoute=1 (path marking enabled on grid)",
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\nСохранено: {path}")
    print(f"Метаданные: {meta_path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Generate dataset with route skill")
    parser.add_argument("--count", type=int, default=400, help="Number of samples")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument("--schema", type=int, default=spec5.SCHEMA, 
                        choices=[2, 3, 4, 5],
                        help="Schema version (default: 5)")
    parser.add_argument("--scenarios", type=int, default=0,
                        help="Independent generated scenes (in-process; 0 = only arenas/live)")
    parser.add_argument("--per-src", type=int, default=4, help="Variants per scene")
    parser.add_argument("--rounds-max", type=int, default=3, help="Random playout rounds")
    parser.add_argument("--no-live", action="store_true", help="Skip live payloads")
    parser.add_argument("--no-arenas", action="store_true", help="Skip playground arenas")
    args = parser.parse_args()
    
    # Шаг 1: проверка GRID_LETTERS
    check_grid_letters()
    
    # Шаг 2: генерация
    samples, stats = generate_with_route(
        args.count, args.seed, args.schema,
        scenarios=args.scenarios, per_src=args.per_src, rounds_max=args.rounds_max,
        include_arenas=not args.no_arenas, use_live=not args.no_live,
    )
    
    if not samples:
        print("\nERROR: нет сгенерированных примеров!")
        sys.exit(1)
    
    # Шаг 3: сохранение
    path = save_samples(samples, stats, args.schema)
    
    # Шаг 4: инструкция для обучения
    print(f"\nГотово! Следующий шаг — обучение:")
    print(f"  cd server")
    print(f"  .venv\\Scripts\\python.exe -m arent.cli train "
          f"--dataset {os.path.basename(path)} "
          f"--name route_s{args.schema}_v1 "
          f"--warm s5focus2 "
          f"--epochs 20 --kind pure --schema {args.schema}")


if __name__ == "__main__":
    main()
