"""Plain-language explanations for every audit event, so clients know what the system did and why."""
class _D(dict):
    def __missing__(self, k): return "?"
E = {
 "register": ("Company workspace created", "Your company account was created. Your data, models, predictions and this log are private to your company; other clients cannot see them."),
 "login": ("Signed in", "A user signed in to your company workspace."),
 "train_requested": ("Training data uploaded", "File '{filename}' ({rows} rows) with known churn outcomes was submitted so the system can learn from your history."),
 "predict_requested": ("Prediction data uploaded", "File '{filename}' ({rows} rows) without churn outcomes was submitted to be scored with your company's saved model."),
 "workflow_started": ("Processing started", "The AI agents (Data, ML, Risk, Offer, Visual) began working through the file in order."),
 "no_model_fallback": ("No trained model yet", "Your company has no trained model, so transparent rules were used instead. Scores are heuristic, not validated. Train a model for reliable predictions."),
 "DataAgent_ok": ("Data Agent finished", "Matched your columns to roles (ID, plan, revenue, contact), removed duplicates, filled gaps and built model-ready features. Contact details were kept separate and are never used to predict."),
 "MLAgent_ok": ("ML Agent finished", "Training: compared several algorithms and ensembles on held-out customers and kept the most accurate. Prediction: applied your company's saved model to the new customers."),
 "RiskAgent_ok": ("Risk Agent finished", "Converted each churn probability into High / Medium / Low using your thresholds and listed the top factors behind each score."),
 "OfferAgent_ok": ("Offer Agent finished", "Matched each at-risk customer to a retention offer based on their plan tier, risk level and main churn driver."),
 "VisualAgent_ok": ("Visual Agent finished", "Prepared the dashboard: risk mix, churn by plan, drivers and business insights."),
 "model_trained": ("New model saved", "Version {version}: '{best}' was the most accurate (ROC-AUC {auc} on unseen customers, {rows} training rows). It is now the active model for all future predictions in your company."),
 "scored": ("Customers scored", "{n} customers were scored with model {model}. Offers are waiting for manager approval; nothing is sent automatically."),
 "failed": ("Job failed", "{reason} No results were produced. Correct the file and upload it again."),
 "offers_approved": ("Offers approved", "{approver} approved {count} offers. Only approved offers can be delivered."),
 "delivery": ("Delivery attempted", "Customer {customer}: {result}. Delivery requires approval, a valid contact and marketing consent. In this version delivery is simulated; no real message is sent."),
 "send_test": ("Test message simulated", "A test send was simulated. Nothing was delivered to any customer."),
 "cancelled": ("Job cancelled", "The job was cancelled by a user."),
 "config_changed": ("Settings changed", "Risk thresholds were updated (High at {high_threshold}, Medium at {medium_threshold}). They apply to new prediction jobs only."),
}
def explain(r):
    ev = r["event"]; d = _D(r["detail"])
    if ev.split("_retry_")[0] != ev:
        t, x = "Agent retried", f"{ev.split('_retry_')[0]} hit a temporary problem and was retried automatically (attempt {ev.split('_retry_')[1]}). Retries are limited."
    else:
        t, x = E.get(ev, (ev.replace("_", " ").capitalize(), "System event."));  x = x.format_map(d)
    return {"ts": r["ts"], "actor": r["actor"], "event": ev, "job_id": r["job_id"], "title": t, "explanation": x}
