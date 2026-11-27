# tests/test_arent_gen_stream_v6.py — TDD для потоковой генерации schema 6 с возобновлением.
#
# Контракты:
#   * пара obs0+obs1 пишется атомарно (или обе строки, или ни одной);
#   * повторный запуск продолжает с сохранённого курсора и не дублирует пары;
#   * результат после обрыва байт-в-байт равен непрерывному прогону;
#   * пользовательские поля сэмпла и schema 6 не меняются.
import copy
import json
import os
import sys
from pathlib import Path

import pytest

SERVER = str(Path(__file__).resolve().parent.parent)
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)

MANIFEST = Path(SERVER) / "arent" / "data" / "samples" / "v44a_full" / "v44a_manifest.json"


@pytest.fixture(scope="module")
def small_pool():
    """Первые сцены v4.4a — достаточно для дешёвого детерминированного smoke."""
    if not MANIFEST.exists():
        pytest.skip("v44a_manifest.json not found")
    from arent.gen_s6_v44a import build_pool_from_manifest
    pool, manifest, fam_counts = build_pool_from_manifest(str(MANIFEST))
    return pool[:6], manifest


def make_generator(tmp_path, pool, manifest, target=6, **kw):
    from arent.gen_stream_v6 import StreamingGenerator
    return StreamingGenerator(
        out_dir=str(tmp_path / "run"),
        dataset_name="test_stream",
        target_pairs=target,
        seed=7,
        per_src=2,
        rounds_max=2,
        pool=pool,
        manifest=manifest,
        schema=6,
        build_route=True,
        **kw,
    )


class TestPairKeys:
    def test_pair_key_stable_and_order_independent_of_meta(self):
        from arent.gen_stream_v6 import pair_key, pair_state_key
        s0 = {"schema": 6, "state": [1.0, 2.0], "cells": [], "targets": [],
              "weapons": [], "mask": {}, "y": {"plan": 1, "target": 2, "weapon": 3},
              "combo_label": {"target": 2}, "combo_mask": [[1]],
              "meta": {"pair": "a:x:0", "phase": "obs0"}}
        s1 = dict(s0, state=[3.0, 4.0], meta={"pair": "a:x:0", "phase": "obs1"})
        a = copy.deepcopy([s0, s1])
        b = copy.deepcopy([s0, s1])
        b[0]["meta"] = {"pair": "other", "phase": "obs0"}
        b[1]["meta"] = {"pair": "other", "phase": "obs1"}
        assert pair_key(a) == pair_key(b)
        assert pair_state_key(a) == pair_state_key(b)

    def test_label_conflict_changes_pair_key_but_not_state_key(self):
        from arent.gen_stream_v6 import pair_key, pair_state_key
        s0 = {"schema": 6, "state": [1.0], "cells": [], "targets": [], "weapons": [],
              "mask": {}, "y": {"plan": 0}, "meta": {"phase": "obs0"}}
        s1 = {"schema": 6, "state": [2.0], "cells": [], "targets": [], "weapons": [],
              "mask": {}, "y": {"plan": 0}, "meta": {"phase": "obs1"}}
        other = copy.deepcopy([s0, s1])
        other[0]["y"] = {"plan": 1}
        assert pair_key(other) != pair_key([s0, s1])
        assert pair_state_key(other) == pair_state_key([s0, s1])


class TestRecovery:
    def test_recover_drops_partial_line_and_orphan_obs0(self, tmp_path, small_pool):
        from arent.gen_stream_v6 import StreamingGenerator, recover_dataset
        pool, manifest = small_pool
        gen = make_generator(tmp_path, pool, manifest, target=2)
        stats = gen.run()
        path = Path(gen.dataset_path)
        good = path.read_bytes()
        assert stats["pairs_written"] == 2

        # (1) неполная JSON-строка в хвосте
        with open(path, "ab") as f:
            f.write(b'{"schema":6,"state":[1,2,3}')
        kept, keys, state_keys, offset = recover_dataset(path)
        assert kept == 2 and offset == len(good)
        assert path.read_bytes() == good

        # (2) полная строка obs0 без пары obs1
        row = json.loads(good.splitlines()[0].decode("utf-8"))
        with open(path, "ab") as f:
            f.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        kept, keys, state_keys, offset = recover_dataset(path)
        assert kept == 2 and path.read_bytes() == good
        assert len(keys) == 2 and len(state_keys) == 2

    def test_recover_empty_file(self, tmp_path):
        from arent.gen_stream_v6 import recover_dataset
        p = tmp_path / "empty.jsonl"
        p.write_bytes(b"")
        assert recover_dataset(p) == (0, [], [], 0)


class TestContinuousParity:
    def test_streaming_matches_dataset_generate_byte_for_byte(self, tmp_path, small_pool):
        from arent import dataset
        pool, manifest = small_pool

        rows, stats = dataset.generate(
            count=12, seed=7, schema=6, per_src=2, rounds_max=2,
            scenario_pool=pool, scenario_manifest=[
                {"family": e["family"], "variant": e["variant"],
                 "geometry_hash": e["geometry_hash"]} for e in manifest.get("scenes", [])[:6]],
            include_arenas=False, use_live=False, build_route=True,
        )
        expected = b"".join(
            (json.dumps(s, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            for s in rows
        )
        gen = make_generator(tmp_path, pool, manifest, target=6)
        gen.run()
        actual = Path(gen.dataset_path).read_bytes()
        assert actual == expected, "потоковая генерация обязана совпадать с dataset.generate()"
        assert stats.get("groups", 0) == gen.stats["groups"]


class TestResume:
    def test_resume_after_forced_interrupt_matches_continuous(self, tmp_path, small_pool):
        """Обрыв после 3-й пары посреди сцены → продолжение даёт тот же файл."""
        pool, manifest = small_pool
        from arent.gen_stream_v6 import StreamingGenerator

        class Boom(RuntimeError):
            pass

        control = make_generator(tmp_path / "control", pool, manifest, target=6)
        control.run()
        expected = Path(control.dataset_path).read_bytes()

        interrupted = make_generator(tmp_path / "resume", pool, manifest, target=6)

        original_write = interrupted._write_pair

        def flaky(pair, diag):
            if interrupted.stats["pairs_written"] >= 3:
                raise Boom("simulated crash")
            return original_write(pair, diag)

        interrupted._write_pair = flaky
        with pytest.raises(Boom):
            interrupted.run()

        partial = Path(interrupted.dataset_path).read_bytes()
        assert len(partial.splitlines()) == 6  # 3 полные пары, без хвоста

        resumed = make_generator(tmp_path / "resume", pool, manifest, target=6)
        resumed.run()
        actual = Path(resumed.dataset_path).read_bytes()
        assert actual == expected
        assert resumed.stats["pairs_written"] == 6
        assert resumed.stats["duplicate_skipped"] >= 1  # сцена переиграна с начала

    def test_corrupt_progress_rebuilds_exact_stats_from_dataset(self, tmp_path, small_pool):
        """Испорченный progress не теряет распределения: они восстанавливаются из журнала."""
        pool, manifest = small_pool
        control = make_generator(tmp_path / "control", pool, manifest, target=6)
        expected = control.run()

        main = make_generator(tmp_path / "main", pool, manifest, target=6)
        main.run()
        ppath = Path(main.progress_path)
        progress = json.loads(ppath.read_text(encoding="utf-8"))
        progress["written_pairs"] = 1  # искусственная рассинхронизация
        ppath.write_text(json.dumps(progress, ensure_ascii=False), encoding="utf-8")

        resumed = make_generator(tmp_path / "main", pool, manifest, target=6)
        actual = resumed.run()
        assert actual["stats_rebuilt"] is True
        assert actual["pairs_written"] == expected["pairs_written"]
        for field in ("families", "route_status", "combo_status", "modes",
                      "phase_counts", "action_types", "maneuvers"):
            assert actual[field] == expected[field], field
        assert Path(resumed.dataset_path).read_bytes() == Path(control.dataset_path).read_bytes()

    def test_ledger_extra_tail_is_truncated_on_resume(self, tmp_path, small_pool):
        """Журнал опередил датасет (авария между fsync'ами) — лишняя запись отбрасывается."""
        pool, manifest = small_pool
        gen = make_generator(tmp_path, pool, manifest, target=2)
        gen.run()
        before = Path(gen.dataset_path).read_bytes()
        with open(gen.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": "orphan", "state_key": "orphan", "diag": {}}) + "\n")

        resumed = make_generator(tmp_path, pool, manifest, target=2)
        stats = resumed.run()
        assert stats["pairs_written"] == 2
        assert len(Path(gen.ledger_path).read_text(encoding="utf-8").splitlines()) == 2
        assert Path(gen.dataset_path).read_bytes() == before

    def test_dataset_ahead_of_ledger_is_truncated_on_resume(self, tmp_path, small_pool):
        """Авария между fsync датасета и журнала: лишняя строка пары убирается."""
        pool, manifest = small_pool
        gen = make_generator(tmp_path, pool, manifest, target=2)
        gen.run()
        before = Path(gen.dataset_path).read_bytes()
        first_pair = before.splitlines()[:2]
        with open(gen.dataset_path, "ab") as f:
            f.write(first_pair[0] + b"\n" + first_pair[1] + b"\n")

        resumed = make_generator(tmp_path, pool, manifest, target=2)
        stats = resumed.run()
        assert stats["pairs_written"] == 2
        assert Path(gen.dataset_path).read_bytes() == before
        assert len(Path(gen.ledger_path).read_text(encoding="utf-8").splitlines()) == 2

    def test_config_mismatch_rejected(self, tmp_path, small_pool):
        pool, manifest = small_pool
        from arent.gen_stream_v6 import ConfigMismatchError
        first = make_generator(tmp_path, pool, manifest, target=2)
        first.run()
        second = make_generator(tmp_path, pool, manifest, target=3)
        with pytest.raises(ConfigMismatchError):
            second.run()

    def test_duplicate_pair_is_not_written_twice(self, tmp_path, small_pool):
        """Повторная попытка записать ту же пару не меняет датасет."""
        from arent.gen_stream_v6 import pair_key
        pool, manifest = small_pool
        gen = make_generator(tmp_path, pool, manifest, target=2)
        gen.run()
        rows = [json.loads(line) for line in Path(gen.dataset_path).read_text(
            encoding="utf-8").splitlines()]
        before = Path(gen.dataset_path).read_bytes()
        pair = [rows[0], rows[1]]
        gen.stats["duplicate_skipped"] = 0
        assert gen._write_pair(pair, {"route_status": "ROUTE_FOUND"}) is False
        assert gen.stats["duplicate_skipped"] == 1
        assert gen.stats["pairs_written"] == 2
        assert Path(gen.dataset_path).read_bytes() == before
        assert pair_key(pair) in gen.written_keys

    def test_label_conflict_is_rejected(self, tmp_path, small_pool):
        """Тот же state_pair с другой разметкой отвергается, файл не портится."""
        import copy
        from arent.gen_stream_v6 import LabelConflictError
        pool, manifest = small_pool
        gen = make_generator(tmp_path, pool, manifest, target=2)
        gen.run()
        rows = [json.loads(line) for line in Path(gen.dataset_path).read_text(
            encoding="utf-8").splitlines()]
        before = Path(gen.dataset_path).read_bytes()
        pair = copy.deepcopy([rows[0], rows[1]])
        pair[0]["y"] = dict(pair[0]["y"], plan=(int(pair[0]["y"]["plan"]) + 1) % 7)
        with pytest.raises(LabelConflictError):
            gen._write_pair(pair, {"route_status": "ROUTE_FOUND"})
        assert gen.stats["label_conflicts"] == 1
        assert Path(gen.dataset_path).read_bytes() == before


class TestContractsAndStats:
    def test_digest_holdout_combo_and_stats(self, tmp_path, small_pool):
        from arent.gen_stream_v6 import StreamingGenerator
        pool, manifest = small_pool
        gen = make_generator(tmp_path, pool, manifest, target=6)
        stats = gen.run()

        assert stats["config"]["pool_digest"] == manifest["pool_digest"]
        assert stats["holdout_scenes"] == 0
        assert stats["combo_mismatches"] == 0
        assert stats["label_conflicts"] == 0
        assert stats["phase_counts"] == {"obs0": stats["pairs_written"],
                                         "obs1": stats["pairs_written"]}
        assert stats["scenes_processed"] > 0
        assert sum(stats["families"].values()) == stats["pairs_written"]
        assert sum(stats["route_status"].values()) == stats["pairs_written"]
        assert sum(stats["action_types"].values()) >= stats["pairs_written"]

        rows = [json.loads(line) for line in Path(gen.dataset_path).read_text(
            encoding="utf-8").splitlines()]
        assert len(rows) == stats["pairs_written"] * 2
        for s0, s1 in zip(rows[::2], rows[1::2]):
            assert s0["schema"] == 6 and s1["schema"] == 6
            assert s0["meta"]["phase"] == "obs0" and s1["meta"]["phase"] == "obs1"
            assert s0["meta"]["pair"] == s1["meta"]["pair"]
            assert s0.get("combo_label") == s1.get("combo_label")
            assert s0.get("combo_mask") == s1.get("combo_mask")
            assert not str(s0["meta"].get("arena", "")).startswith(("ho_", "ho2_", "ho3_"))

        progress = json.loads(Path(gen.progress_path).read_text(encoding="utf-8"))
        assert progress["written_pairs"] == stats["pairs_written"]
        ledger = [json.loads(line) for line in Path(gen.ledger_path).read_text(
            encoding="utf-8").splitlines()]
        assert len(ledger) == stats["pairs_written"]
        assert set(r["key"] for r in ledger) == set(gen.written_keys)
        assert set(progress["stats"]["route_status"]) == set(stats["route_status"])

        on_disk = json.loads(Path(gen.stats_path).read_text(encoding="utf-8"))
        assert on_disk["actual_unique_pairs"] == stats["pairs_written"]
        assert on_disk["target_unique_pairs"] == 6

    def test_no_partial_pair_in_progress_after_crash(self, tmp_path, small_pool):
        """После обрыва progress и датасет описывают одно и то же число пар."""
        pool, manifest = small_pool
        from arent.gen_stream_v6 import StreamingGenerator

        class Boom(RuntimeError):
            pass

        gen = make_generator(tmp_path, pool, manifest, target=6)
        original = gen._write_pair

        def flaky(pair, diag):
            if gen.stats["pairs_written"] >= 2:
                raise Boom()
            return original(pair, diag)

        gen._write_pair = flaky
        with pytest.raises(Boom):
            gen.run()
        progress = json.loads(Path(gen.progress_path).read_text(encoding="utf-8"))
        assert progress["written_pairs"] == 2
        assert len(Path(gen.ledger_path).read_text(encoding="utf-8").splitlines()) == 2
        assert len(Path(gen.dataset_path).read_bytes().splitlines()) == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
