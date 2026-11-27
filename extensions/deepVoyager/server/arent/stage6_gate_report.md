=== Stage 6 Gate (FULL): route_s5_v3 vs route_s5_v1 ===
cfg: schema=5 val_frac=0.85 seed=7 hidden=96 head=24

[1] scenario_sources(50, seed=7)
    валидных сцен: 50
[2] dataset.generate(count=400, per_src=3, rounds_max=2, build_route=True)
    сгенерировано 400 за 86.7 c, пропущено 0, групп 35
    с маршрутом '~': 217 (54%)

[3] split_grouped(frac=0.85, seed=7): train=350 val=50 groups=35
    val с маршрутом: 26; train с маршрутом: 191

    sanity: len(state)=[502], после удаления pathMarked=[501]
[4] route_s5_v3 (state=502, с pathMarked):
  v3         joint_nll              6.7711
  v3         joint_decode_accuracy  0.24
  v3         cell                   0.58
  v3         target                 0.48
  v3         weapon                 0.7
  v3         n                      50
  v3         n_joint                50

[5] route_s5_v1 (state=501, pathMarked удалён из state):
  v1         joint_nll              7.6514
  v1         joint_decode_accuracy  0.12
  v1         cell                   0.4
  v1         target                 0.4
  v1         weapon                 0.52
  v1         n                      50
  v1         n_joint                50

[6] только val-примеры с маршрутом '~' (n=26):
  v1/route   joint_nll              10.44582
  v1/route   joint_decode_accuracy  0.038
  v1/route   cell                   0.308
  v1/route   target                 0.385
  v1/route   weapon                 0.308
  v3/route   joint_nll              10.0642
  v3/route   joint_decode_accuracy  0.115
  v3/route   cell                   0.538
  v3/route   target                 0.423
  v3/route   weapon                 0.423

====================================================================
ИТОГ (один grouped val-сплит из той же генерации, n=50)
====================================================================
  metric               |  route_s5_v1 |  route_s5_v3 |     diff
  --------------------------------------------------------------
  joint_nll            |       7.6514 |       6.7711 |  -0.8803
  decode_acc           |       0.1200 |       0.2400 |  +0.1200
  cell_acc             |       0.4000 |       0.5800 |  +0.1800
  target_acc           |       0.4000 |       0.4800 |  +0.0800
  weapon_acc           |       0.5200 |       0.7000 |  +0.1800

  на маршрутных примерах (n=26):
  joint_nll_route      |      10.4458 |      10.0642 |  -0.3816
  decode_acc_route     |       0.0380 |       0.1150 |  +0.0770

  v3 лучше по joint_nll: True
  v3 лучше по decode_acc: True
  ВАЖНО: v3 выбирался по этому же val (model_best по val.joint_nll), поэтому его NLL
  смещён в свою пользу; у v1 такого преимущества нет. Отдельного test-сплита нет.
