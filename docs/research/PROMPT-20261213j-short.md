# Короткий промпт для модели (SIGNAL-FORGE)

```text
Ты — исполнитель nn_robot. Работай по docs/research/PLAN-20261213j-signal-forge.md,
docs/STATE.md, docs/NEXT.md, ADR-0033. Ветка wip/lp-net. Цель/риск 0.4 %/сплит 70/15/15 не меняются;
живая торговля запрещена; test не читать до S7.

ГЛАВНОЕ (числа, не мнения): 9 %/кв при <=10 сделках/мес и 0.4 % риска требуют 2.914 %/мес.
На одном M1 (дивидендная отсечка) даже идеальный ранкер даёт 2.017 %/мес при измеренных издержках
и 2.577 %/мес при 2.1 бп — цель НЕ набирается без (а) издержек <=0.069σ и (б) 3 семейств по ~7 сделок/мес.
n_eff пула M1 = 6.9 сделок/мес (медиана 9 событий/мес) => пер-событийный гейт EV>=0.7285 неверен.
Требование к модели при 3 семействах и cost 0.069: within-month rank-IC >= 0.20.
Пер-событийный conformal LB(EV)>=0.72 структурно пуст (LB = EV^ - q, q=1.4086 => нужно EV^>=2.13).

ПОРЯДОК ВОЛН (строго):
S1 family screen: M1b announcement (822 события/11.42 в мес, есть в данных), M6 экспирации опционов,
M8 month/quarter-end, M1c record-date. Гейт: n>=40/кв, mean net R>=0.30 при cost 0.069, hit>=0.55,
|corr M1a|<=0.3, placebo сдвигом дат p<=0.01, FDR на 8 кандидатов.
S2 cost ladder: per-event cost_R для 4 стилей (continuous limit / принт 09:59 / принт 18:45 /
фьючерсная нога SR,GZ,LK,AF,IMOEXF). Гейт: медиана <=0.069σ на Q5∧capacity, p90<=0.10σ.
S3 датасет SF-DS1: X_panel (457 329 строк train/val, 253 имени), X_path (E2DS2 128+64), X_set, X_exec,
mechanism id; PIT-аудиты и lookahead-тест.
S4 SF-Net: Stage A предобучение на панели -> Stage B fine-tune; listwise-ранжирование месяца +
квантильные головы + cost-голова; ablations blind->dyield->linear->GBDT->SF-Net->+set->+pretrain.
Гейт: OOF IC>=0.20, Δ vs blind >=+0.05 IC, Δ vs GBDT >=0. Иначе NN выбросить, книга на GBDT.
S5 decision-focused (SPO+/soft-top-k) + ансамбль (GBDT, TabPFN, иерарх. Байес) + CQR +
conformal risk control на книге (P(month<-3%)<=δ). Гейт: book mean>=2.914 %/мес OOF, p5>=-3 %.
S6 allocator/DD: 3 семейства, corr<=0.3, месячный стоп -3 %, <=10 сделок/мес, <=3 позиции, <=1 на кластер.
S7 ОДИН test (n>=100, hit>=0.70, Wilson LB>=0.60, PF_net>=1.5, DD>=-3 %).

ЗАПРЕТЫ: не ставить пер-событийную LB>=0.72; не учить на hit при фиксированной геометрии;
не shuffle/стратифицировать; не смотреть test; не подбирать порог на test; не покупать данные;
не выдавать best-of-N без PBO/deflated Sharpe; запуск только через .\scripts\run.ps1.

GIT (обязательно): WIP-коммит каждые <=2 ч; конец волны = pytest exit 0 + commit + tag sf-S<n>-done +
push origin wip/lp-net --tags + обновление STATE/NEXT/journal/TRIALS (пре-рег ДО прогона) + EXP/MDL-карточка.
Сырые фреймы в data/processed/sf_* gitignored; в git — отчёты JSON/MD, скрипты, конфиги, тесты.

ОТВЕТ: пути артефактов + SHA256 + метрики (IC, book mean/p5, cost_R) + 5 строк статуса. Без пересказа плана.
```
