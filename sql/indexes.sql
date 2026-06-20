-- full table scan по таблицам в десятки миллионов строк.

CREATE INDEX IF NOT EXISTS idx_app_train_sk_id_curr ON application_train ("SK_ID_CURR");
CREATE INDEX IF NOT EXISTS idx_app_test_sk_id_curr ON application_test ("SK_ID_CURR");

CREATE INDEX IF NOT EXISTS idx_bureau_sk_id_curr ON bureau ("SK_ID_CURR");
CREATE INDEX IF NOT EXISTS idx_bureau_sk_id_bureau ON bureau ("SK_ID_BUREAU");

CREATE INDEX IF NOT EXISTS idx_bureau_balance_sk_id_bureau ON bureau_balance ("SK_ID_BUREAU");

CREATE INDEX IF NOT EXISTS idx_pos_cash_sk_id_curr ON "POS_CASH_balance" ("SK_ID_CURR");
CREATE INDEX IF NOT EXISTS idx_pos_cash_sk_id_prev ON "POS_CASH_balance" ("SK_ID_PREV");

CREATE INDEX IF NOT EXISTS idx_credit_card_sk_id_curr ON credit_card_balance ("SK_ID_CURR");
CREATE INDEX IF NOT EXISTS idx_credit_card_sk_id_prev ON credit_card_balance ("SK_ID_PREV");

CREATE INDEX IF NOT EXISTS idx_prev_app_sk_id_curr ON previous_application ("SK_ID_CURR");
CREATE INDEX IF NOT EXISTS idx_prev_app_sk_id_prev ON previous_application ("SK_ID_PREV");

CREATE INDEX IF NOT EXISTS idx_installments_sk_id_curr ON installments_payments ("SK_ID_CURR");
CREATE INDEX IF NOT EXISTS idx_installments_sk_id_prev ON installments_payments ("SK_ID_PREV");