# Таблиці розділу 5 (для звіту)

Ідентифікатори коду наведено як `моноширинний` текст; шляхи — від кореня репозиторію (`src/…`).
Доба в коді d = t − 1 (у звіті доби нумеруються від 1). Фази доби: ARRIVAL 0,0; DEMAND 0,1; CONTROL 0,2;
ORDER 0,3; ALLOCATE 0,4; RECORD 0,9 (`src/model/phases.py`).

## Таблиця 5.1 — Елемент мережі Петрі → реалізація

### Позиції (табл. 4.2)

| Позиція | Зміст | Реалізація в коді | Файл |
|---|---|---|---|
| P_так,i | Такт добового генератора попиту | Цикл `for d in range(T)` з очікуванням `wait_until(env, d, DEMAND)` у процесі `demand`; окремого поля немає | `model/processes.py` |
| P_поп,i | Попит поточної доби, од. | Значення `paths.demand[i, d]`, що передається в `Warehouse.sell(demand)`; накопичується в `Warehouse.demand_total` (Σ_k D_i(k)) | `model/processes.py`, `model/nodes.py` |
| P_зап,i | Запас регіону в наявності, од. | `Warehouse.on_hand`; початкове значення `Warehouse.initial` = I_0,i | `model/nodes.py`, `model/network.py` (`initial_state`) |
| P_прод,i | Накопичені продажі, од. | `Warehouse.sales` | `model/nodes.py` |
| P_втр,i | Накопичений втрачений попит, од. | `Warehouse.lost` | `model/nodes.py` |
| P_пер,i | Таймер перегляду регіону | Умова `d % policy.review_period(r) == 0` у процесі `order` (7 діб у push, 1 доба в pull) | `model/processes.py`, `policies/*.py` (`review_period`) |
| P_зам,i | Замовлення регіону до ЦС, од. | Елемент словника `Network.orders[i]` (діє одну добу, очищується на початку фази ORDER) | `model/network.py`, `model/processes.py` |
| P_пер,ЦС | Таймер перегляду ЦС | Умова `d % R_c == 0` у процесі `order` | `model/processes.py` |
| P_зам,ЦС | Замовлення ЦС виробникам, од. | Локальна змінна `q` у `order`, що передається в `CentralWarehouse.order(q)`; сумарно `CentralWarehouse.ordered` (Q_ЦС(t)), число замовлень `n_orders` | `model/processes.py`, `model/nodes.py` |
| P_зап,ЦС | Запас ЦС у наявності, од. | `CentralWarehouse.on_hand`; початкове значення `initial` = I_0,ЦС | `model/nodes.py` |
| P_т,i | Таймер підмережі керування | Процес `control`: щодоби викликає `policy.control_update(вузол, d)`; push сам відсіює доби, не кратні 7 | `model/processes.py`, `policies/push.py` |
| P_s,i, P_S,i | Рівні s і S політики push | `node.state["s"]`, `node.state["S"]` (ставить `Push._set_levels` через `reorder_levels`) | `policies/push.py` |
| P_B,i | Буфер B політики pull | `node.state["dbm"].B` (`BufferManager.B`); B_min — `BufferManager.B_min` | `policies/pull.py`, `policies/dbm.py` |
| «У дорозі» (не позиція) | Маркери в незавершених спрацюваннях T_відв,i і T_пост | `Warehouse.in_transit` = M_τ(T_відв,i); `CentralWarehouse.in_transit` = M_τ(T_пост) | `model/nodes.py` |

### Переходи (табл. 4.3)

| Перехід | Затримка τ | π | Фаза доби | Реалізація в коді | Файл |
|---|---|---|---|---|---|
| T_поп,i | 1 доба | 6 | DEMAND | Процес `demand`: читає `paths.demand[i, d]` (D_i(k) за (4.4)–(4.5), згенеровано наперед) | `model/processes.py`, `inputs/demand.py`, `inputs/paths.py` |
| T_прод,i | 0 | 5 | DEMAND | `Warehouse.sell`: `sold = min(D, on_hand)`; `on_hand -= sold`; `sales += sold` | `model/nodes.py` |
| T_втр,i | 0 | 4 | DEMAND | Той самий `Warehouse.sell`: `lost += D − sold` (інгібіторна дуга означає, що втрата настає лише при `on_hand = 0`) | `model/nodes.py` |
| T_пер,i | R_r = 7 (push), 1 (pull) | 2 | ORDER | Процес `order`: `q = policy.order_qty(r, d)` (перевірка `check_order`); при q > 0 — запис у `Network.orders[i]`. Push: (4.24), pull: (4.28) | `model/processes.py`, `policies/push.py`, `policies/pull.py` |
| T_відв,i | L_r,i за (4.11) | 1 | ALLOCATE (початок), ARRIVAL (завершення) | Процес `allocate`: `x = policy.allocate(orders, cw.on_hand, regions)`; `CentralWarehouse.ship(x_i)`, `Warehouse.dispatch(x_i)`; партія приходить через `paths.Lr[i, d]` діб у процесі `deliver` → `Warehouse.receive`. Розподіл: push (4.25) `proportional_floor`, pull (4.31) `Pull.allocate`. Обмеження (4.14) перевіряє `check_allocation` | `model/processes.py`, `policies/base.py`, `policies/push.py`, `policies/pull.py`, `model/invariants.py` |
| T_пер,ЦС | R_c = 7 | 2 | ORDER | Процес `order`, гілка `d % R_c == 0`: `q = policy.order_qty(cw, d)` | `model/processes.py` |
| T_пост | L_c за (4.6) | 2 | ORDER (початок), ARRIVAL (завершення) | `CentralWarehouse.order(q)` та процес `deliver(net, cw, q, d + paths.Lc[d // R_c])` → `CentralWarehouse.receive`. Початкові партії конвеєра запускає `build_network` | `model/processes.py`, `model/nodes.py`, `model/network.py` |
| T_прог,i (лише push) | 7 діб | 3 | CONTROL | `Push.control_update`: раз на 7 діб оновлює `HoltWinters.update(y)` і рівні s, S | `policies/push.py`, `forecast/holt_winters.py` |
| T_DBM,i (лише pull) | 1 доба | 3 | CONTROL | `Pull.control_update` → `BufferManager.update(on_hand, allowance)`: зона (4.29), для ЦС — за буфером у наявності B − A_ЦС(k), лічильники, правило (4.30) | `policies/pull.py`, `policies/dbm.py` |

Примітки. (1) Спрацювання із затримкою моделюються процесом `deliver`: партія з'являється на складі у фазі ARRIVAL
доби `d + ⌈L⌉`, тобто раніше за всі інші події цієї доби. (2) Замовлення, розміщене в добу d, не може надійти
раніше доби d + 1 (L ≥ 1). (3) Подію 9 (кінець перехідного періоду) мережа не описує; у коді це базові значення
лічильників, що фіксуються в кінці доби T_w (`Collector.record`, `Baseline`).

## Таблиця 5.2 — Основні змінні та параметри

| Ім'я в коді | Позначення | Зміст | Одиниці | Де задається |
|---|---|---|---|---|
| `demand.mu[i]` | μ_i | Базовий середньодобовий попит регіону i | од./добу | `config.py`: `DemandParams.mu` |
| `demand.s_m` | s_m | Помісячні сезонні індекси (12 значень, середнє 1) | — | `config.py`: `DemandParams.s_m` |
| `demand.kappa` | κ | Амплітуда сезонності: індекс 1 + κ(s_m − 1) | — | `config.py`: `DemandParams.kappa` |
| `demand.c_cv` | c | Коефіцієнт варіації попиту: σ = c·μ_i(k) | — | `config.py`: `DemandParams.c_cv` |
| `leadtime.*` | L_c | Час поставки ЦС: виробництво + море + митниця + порт; E[L_c] — `mean_L_c` | діб | `config.py`: `LeadTimeParams` |
| `delivery.L_r[i]` | L_r,i | Носій дискретного рівномірного часу доставки з ЦС до регіону i | діб | `config.py`: `DeliveryParams.L_r` |
| `push.R_r`, `push.R_c` | R_r, R_c | Періоди перегляду регіону і ЦС | діб | `config.py`: `PushParams`; `Config.R_c` |
| `push.a`, `push.b`, `push.g` | a, b, g | Параметри згладжування рівня, тренду, сезонності Холта–Вінтерса | — | `config.py`: `PushParams`; значення підбирає `tune-hw` |
| `push.omega`, `push.sigma_per_mad` | ω, 1,25 | Згладжування MAD і відношення σ/MAD | —, — | `config.py`: `PushParams` |
| `push.k` | k | Коефіцієнт страхового запасу | — | `None`, доки не відкалібровано (`experiment/calibrate.py`) |
| `pull.f` | f | Коефіцієнт початкового буфера B_0 = ⌈f·d_max·T_rep⌉ | — | `None`, доки не відкалібровано (`experiment/calibrate.py`) |
| `pull.theta_R` | θ_R | Гранична частка червоних діб у вікні W | — | `config.py`: `PullParams` |
| `pull.k_G` | k_G | Кількість вікон W поспіль у зеленій зоні | вікон | `config.py`: `PullParams` |
| `pull.buffer_step` | Δ | Крок зміни буфера (1/3: ×4/3 або ×2/3) | — | `config.py`: `PullParams` |
| `Config.T_rep_region(i)`, `T_rep_cw`, `W_region(i)`, `W_cw`; `pull.W_min` | T_rep,i, T_rep,ЦС, W_i, W_ЦС, W_min | Час поповнення (4.26) і вікно спостереження DBM (4.30) | діб | `config.py`: властивості `Config` |
| `horizon.T`, `horizon.T_w` | T, T_w | Довжина прогону і тривалість перехідного періоду | діб | `config.py`: `HorizonParams` |
| `horizon.beta_target` | β\* | Цільовий рівень доступності | — | `config.py`: `HorizonParams` |
| `node.on_hand` | M(P_зап,i), M(P_зап,ЦС) | Запас у наявності | од. | `model/nodes.py`; початок — `initial_state` |
| `node.in_transit` | M_τ(T_відв,i), M_τ(T_пост) | Запас у дорозі (з ЦС до регіону / від виробників) | од. | `model/nodes.py`; змінюють `dispatch`, `order`, `receive` |
| `node.IP` | IP_i, IP_ЦС | Позиція запасу: `on_hand + in_transit` (4.12), (4.13) | од. | `model/nodes.py`: властивість `IP` |
| `Warehouse.sales`, `Warehouse.lost` | M(P_прод,i), M(P_втр,i) | Накопичені продажі і втрачений попит | од. | `model/nodes.py`; метод `sell` |
| `node.state["s"]`, `node.state["S"]` | s, S | Точка замовлення і рівень поповнення політики push (цілі) | од. | `policies/push.py`: `reorder_levels`, `Push.control_update` |
| `dbm.B`, `dbm.B_min` | B, B_min | Поточний буфер і його нижня межа; B_0 при старті | од. | `policies/pull.py`: `buffer_sizes`; `policies/dbm.py`: `BufferManager` |
| `dbm.n_R` (властивість), `dbm.n_G` | n_R, n_G | Червоні доби серед останніх W; зелені доби поспіль | діб | `policies/dbm.py`: `BufferManager.update` |
| `initial` (`InitialStateParams`) | I_0,i, I_0,ЦС | Початковий запас (умовне правило: `region_cover_days`, `cw_cover_days` діб середнього попиту) | од. | `config.py`: `InitialStateParams`; `model/network.py`: `initial_state` |

## Таблиця 5.3 — Структура модулів

| Модуль | Призначення | Формули |
|---|---|---|
| `config.py` | Усі числові параметри (незмінні `dataclass`); похідні величини T_rep, W | (4.10), (4.26), (4.30) |
| `rng.py` | Незалежні потоки випадкових чисел (`PCG64`) для кожного вхідного процесу; спільні випадкові числа (CRN) | розд. 4.2 |
| `inputs/calendar.py` | Календар року і траєкторія середнього попиту μ_i(k) | (4.2)–(4.3) |
| `inputs/demand.py` | Попит від'ємного біноміального закону через суміш Гамма–Пуассон | (4.4)–(4.5) |
| `inputs/leadtime.py` | Часи поставки L_c (складові, митниця) і L_r,i; моменти E[L_c], σ[L_c] | (4.6)–(4.11) |
| `inputs/paths.py` | Вхідні траєкторії `InputPaths` на весь горизонт, однакові для обох політик | (4.2)–(4.11) |
| `inputs/check.py` | Вибіркова перевірка генераторів (середнє, σ, K–S, χ²) | розд. 6 |
| `model/phases.py` | Фази доби; відповідність пріоритетів переходів | табл. 4.3 |
| `model/nodes.py` | Склади: розмітка позицій, `IP`, `sell`, `dispatch`, `receive`, `order`, `ship` | (4.12), (4.13) |
| `model/processes.py` | Процеси SimPy: `deliver`, `demand`, `control`, `order`, `allocate`, `record` | табл. 4.3; (4.14) |
| `model/network.py` | Збирання мережі, початковий стан, запуск процесів | (4.16) (W_0), табл. 4.2 |
| `model/invariants.py` | Виконувані перевірки балансу під час прогону | (4.14)–(4.16) |
| `policies/base.py` | Інтерфейс `Policy`; пропорційний розподіл із округленням донизу | (4.25) |
| `policies/push.py` | Політика push: рівні s, S, обсяг замовлення, розподіл | (4.22)–(4.25) |
| `policies/pull.py` | Політика pull: B_0, d_max, обсяг замовлення, розподіл за проникненням | (4.26)–(4.28), (4.31) |
| `policies/dbm.py` | Динамічне керування буфером: зони, лічильники, правило «too much red / green» | (4.29), (4.30) |
| `policies/order_mean.py` | Допоміжна політика «замовляти середнє» для верифікації моделі | — |
| `forecast/holt_winters.py` | Мультиплікативний Холт–Вінтерс, MAD, σ_w, прогноз D̂(H) | (4.17)–(4.22) |
| `forecast/tune.py` | Підбір a, b, g мінімізацією середньоквадратичної похибки прогнозу (`tune-hw`) | розд. 4.4 |
| `stats/collector.py` | Накопичувачі статистики на інтервалі K = {T_w + 1, …, T}; базові значення на T_w | (4.32)–(4.34) |
| `stats/metrics.py` | Критерії β, β_i, Ī, Ī_tr за завершеним прогоном | (4.32)–(4.34) |
| `stats/recorder.py` | Необов'язковий добовий слід стану (для рисунків і Велча) | — |
| `run.py` | Одна реплікація: входи → мережа → SimPy → критерії | розд. 4.6 |
| `experiment/policies.py` | Реєстр політик і підстановка θ (k або f) у конфігурацію | — |
| `experiment/replications.py` | Незалежні реплікації, довірчі інтервали, паралельні процеси | розд. 4.6 |
| `experiment/calibrate.py` | Калібрування k або f до β\* = 0,95 методом бісекції на CRN | (4.35) |
| `experiment/welch.py` | Метод Велча: довжина перехідного періоду T_w | розд. 1.2, 5.6 |
| `cli.py`, `__main__.py` | Команди `check-inputs`, `tune-hw`, `welch`, `calibrate`, `run` | — |
| `plots.py` | Рисунки розділів 5–7 (українські підписи) | — |
