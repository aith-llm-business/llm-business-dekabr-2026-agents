# Результаты оценки сборки контекста

- Ретривер: `eval.baseline_retriever:retrieve_kb`
- Тестовый набор: `eval/testset.jsonl` (44 вопросов)
- K = 3

## Итог

| Группа | N | Hit Rate@K | MRR@K |
|---|---|---|---|
| **все с ответом** | 40 | **1.000** | **0.942** |
| complex | 14 | 1.000 | 0.964 |
| typical | 26 | 1.000 | 0.929 |

Вопросов без ответа: 4.
При пороге score < 4.0: корректно отклонено 0.750, ошибочно отклонено вопросов с ответом: 2.

## По вопросам

| id | тип | вопрос | эталон | найдено (score) | ранг |
|---|---|---|---|---|---|
| q01 | typical | Сколько обычно идёт курьерская доставка в Москве после передачи заказа в доставку? | delivery_terms | delivery_terms (5.24), order_status (3.90), order_cancel (3.67) | 1 |
| q02 | typical | Если я оформил и оплатил заказ до 14:00 по Москве, когда его передадут в доставку? | delivery_terms | delivery_terms (10.84), escalation (5.18), pickup_points (5.16) | 1 |
| q03 | typical | Доставляет ли курьер по воскресеньям и в какие часы он обычно работает? | delivery_terms | delivery_terms (5.41), pickup_points (3.51), order_status (2.51) | 1 |
| q04 | typical | Сколько может занять доставка Почтой России? | delivery_terms | returns_process (3.54), delivery_cost (2.97), delivery_terms (1.93) | 3 |
| q05 | complex | Заказ опаздывает уже на четыре дня относительно обещанной даты. Куда обращаться? | delivery_terms, escalation | escalation (6.14), delivery_terms (3.86), refunds (3.81) | 1 |
| q06 | complex | Заказ в крупный город обычно едет 3–5 дней, но статус «Собирается» не меняется уже три рабочих дня. Что делать? | delivery_terms, escalation, order_status | order_status (14.32), delivery_terms (10.96), delivery_cost (6.42) | 1 |
| q07 | typical | Сколько стоит доставка в пункт выдачи и от какой суммы она бесплатная? | delivery_cost | delivery_cost (7.22), promo_codes (3.91), returns_general (3.76) | 1 |
| q08 | complex | Будет ли бесплатной доставка в пункт выдачи, если товары стоят 1 600 ₽, но 200 ₽ оплачены бонусами? | delivery_cost | delivery_cost (12.69), returns_process (6.74), delivery_terms (4.48) | 1 |
| q09 | typical | Сколько стоит подъём крупногабаритного товара на этаж без лифта? | delivery_cost | delivery_cost (14.59), returns_nonreturnable (1.98), promo_codes (1.77) | 1 |
| q10 | typical | Как получить заказ в пункте выдачи, если его забирает мой друг? | pickup_points | pickup_points (3.38), order_cancel (2.98), order_status (2.53) | 1 |
| q11 | typical | На сколько дней хранится заказ в пункте выдачи и можно ли продлить срок? | order_status, pickup_points | pickup_points (8.41), delivery_terms (2.46), order_change (2.14) | 1 |
| q12 | complex | Если я не заберу заказ из пункта выдачи за семь дней, вернут ли стоимость доставки? | delivery_cost, order_cancel, pickup_points | returns_general (4.03), delivery_cost (3.47), pickup_points (3.12) | 2 |
| q13 | typical | Можно ли вскрыть коробку и примерить обувь в пункте выдачи до оплаты? | pickup_points | pickup_points (7.82), promo_codes (2.67), returns_nonreturnable (2.52) | 1 |
| q14 | typical | Что означает статус «Передан в доставку» и где взять трек-номер? | order_status | order_status (13.03), order_change (4.68), order_cancel (2.19) | 1 |
| q15 | typical | Сколько обычно длится статус «Собирается» и что делать, если он не меняется больше двух рабочих дней? | order_status | order_status (12.40), escalation (5.79), order_change (4.63) | 1 |
| q16 | complex | Статус заказа не обновляется уже четыре дня. Нужно ли обращаться к оператору? | escalation, order_status | order_status (6.98), escalation (4.03), delivery_terms (3.23) | 1 |
| q17 | typical | Можно ли поменять адрес доставки, если заказ уже оплачен, но ещё не начали собирать? | order_change | order_change (12.57), order_status (6.03), delivery_cost (3.93) | 1 |
| q18 | complex | Заказ уже передан в доставку. Можно ли сменить пункт выдачи или перенести дату курьера? | order_change | order_change (10.39), delivery_terms (4.89), pickup_points (4.29) | 1 |
| q19 | typical | Можно ли добавить ещё один товар в уже оформленный заказ? | order_change | pickup_points (5.01), order_change (3.65), promo_codes (2.97) | 2 |
| q20 | typical | Можно ли изменить способ оплаты после того, как заказ уже оплачен? | order_change | order_change (8.72), refunds (4.37), delivery_cost (3.90) | 1 |
| q21 | typical | Как отменить заказ, который ещё не передан в доставку? | order_cancel | order_status (4.27), pickup_points (4.25), order_cancel (3.79) | 3 |
| q22 | complex | Заказ уже отправили. Как отказаться от него и что будет с оплатой? | order_cancel, pickup_points, refunds | order_cancel (4.49), order_change (4.22), pickup_points (3.93) | 1 |
| q23 | typical | Если магазин отменил заказ из-за отсутствия товара, как вернут деньги? | order_cancel, refunds | refunds (4.56), order_cancel (4.29), payment_methods (3.33) | 1 |
| q24 | typical | Сколько дней есть на возврат товара надлежащего качества и в каком состоянии его примут? | returns_general | returns_general (6.63), returns_nonreturnable (3.93), defective_goods (3.22) | 1 |
| q25 | complex | Можно ли вернуть только один товар из заказа и могут ли удержать доставку? | delivery_cost, returns_general | returns_general (6.91), promo_codes (5.98), pickup_points (4.25) | 1 |
| q26 | complex | Хочу вернуть нижнее бельё, которое не использовал. Примут ли его? | returns_general, returns_nonreturnable | returns_nonreturnable (8.51), returns_general (5.60), returns_process (3.30) | 1 |
| q27 | typical | Можно ли вернуть закрытую косметику или парфюм, если защитная плёнка целая? | returns_nonreturnable | returns_nonreturnable (14.92), refunds (4.25), returns_general (1.85) | 1 |
| q28 | typical | Где в личном кабинете оформить возврат и сколько времени есть, чтобы передать товар после заявления? | returns_process | returns_process (4.92), delivery_terms (3.61), order_status (3.33) | 1 |
| q29 | typical | Сколько стоит возврат курьером, если товар оказался бракованным? | defective_goods, returns_process | defective_goods (5.63), returns_process (3.87), order_status (2.48) | 1 |
| q30 | typical | Сколько времени магазин проверяет товар после того, как он поступил на склад? | returns_process | returns_process (4.65), escalation (3.74), pickup_points (3.56) | 1 |
| q31 | typical | Через сколько дней вернут деньги после одобрения возврата на банковскую карту? | refunds | refunds (10.81), payment_methods (4.28), returns_process (4.07) | 1 |
| q32 | typical | Я оплатил заказ через СБП. На какой счёт и в какой срок придут деньги при возврате? | refunds | refunds (9.14), payment_methods (8.23), order_cancel (3.99) | 1 |
| q33 | complex | Карта, с которой я платил, закрыта. Потеряются ли деньги при возврате? | refunds | refunds (11.22), order_cancel (3.15), payment_methods (2.28) | 1 |
| q34 | complex | Пришло одобрение возврата, но прошло уже 12 рабочих дней, а денег нет. Что делать? | escalation, refunds | refunds (9.56), escalation (6.13), returns_process (5.38) | 1 |
| q35 | typical | Можно ли применить промокод после оформления заказа? | promo_codes | promo_codes (5.79), delivery_cost (3.46), pickup_points (2.85) | 1 |
| q36 | typical | Можно ли одновременно оплатить часть заказа бонусными баллами и применить промокод? | promo_codes | promo_codes (9.68), refunds (6.62), delivery_cost (5.49) | 1 |
| q37 | typical | Когда начислят бонусные баллы за доставленный заказ и сколько процентов начисляется? | promo_codes | promo_codes (13.11), refunds (3.91), delivery_cost (3.64) | 1 |
| q38 | complex | Товар повредили при доставке. Что нужно сделать и в какой срок сообщить о повреждении, если заметил его дома? | defective_goods, pickup_points | defective_goods (12.09), pickup_points (5.17), delivery_terms (4.35) | 1 |
| q39 | complex | У техники обнаружился недостаток через полтора года, а гарантия производителя не указана. Можно ли предъявить требование? | defective_goods | defective_goods (11.00), payment_methods (6.25), returns_general (3.08) | 1 |
| q40 | complex | Сумма спорного возврата 15 000 ₽, а клиент требует компенсацию. Может ли агент сам решить вопрос? | defective_goods, escalation | escalation (18.55), order_status (3.24), defective_goods (2.96) | 1 |
| q41 | no_answer | Можно ли обменять купленную футболку на другой размер без оформления возврата? | — | defective_goods (3.96), delivery_cost (3.82), returns_nonreturnable (2.66) | n/a |
| q42 | no_answer | Сколько стоит международная доставка заказа в Германию? | — | promo_codes (4.36), delivery_cost (2.44), returns_nonreturnable (1.68) | n/a |
| q43 | no_answer | Как подать заявку на работу курьером в магазин? | — | delivery_terms (2.42), pickup_points (1.72), order_status (1.61) | n/a |
| q44 | no_answer | Можно ли отслеживать заказ, оформленный через сторонний маркетплейс? | — | order_cancel (3.54), order_status (3.52), order_change (1.75) | n/a |

## Промахи (для разбора ошибок)

Промахов нет.
