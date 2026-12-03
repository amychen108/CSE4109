import joblib
import math
import os
import re
import pandas as pd
import streamlit as st
from datetime import datetime

from src.backend.predictor import predict_m5

import sklearn.compose._column_transformer as column_transformer


if not hasattr(column_transformer, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass

    column_transformer._RemainderColsList = _RemainderColsList


# ─────────────────────────────────────────────
# Model Loading (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    """Load available models, falling back to the text-only baseline."""
    models = {}
    for name in ["m1", "m2", "m3", "m4"]:
        try:
            models[name] = joblib.load(f"models/{name}.pkl")
        except Exception as error:
            if name == "m1":
                try:
                    models[name] = joblib.load("models/baseline_model.pkl")
                    st.warning(
                        "Personalized models are unavailable in this environment. "
                        "Using the text-only baseline model."
                    )
                except Exception:
                    models[name] = None
            else:
                models[name] = None
            if name != "m1":
                st.info(f"Model {name} is unavailable: {error}")

    # M5 = M4 with class weights (its ESI 4 step is turned off). Without it, the app uses M4.
    models["m5"] = None
    if os.path.exists("models/m5.pkl"):
        try:
            models["m5"] = joblib.load("models/m5.pkl")
        except Exception as error:
            print(f"Model m5 is unavailable: {error}")
    return models


# ─────────────────────────────────────────────
# Feature Extraction Helpers
# ─────────────────────────────────────────────
def count_meds(meds_text):
    if not meds_text or not meds_text.strip():
        return 0
    parts = re.split(r"[;\n,]", meds_text)
    return len([p for p in parts if p.strip()])


def extract_med_flags(meds_text):
    txt = (meds_text or "").lower()
    return {
        "has_insulin":   int(bool(re.search(r"insulin", txt))),
        "has_anticoag":  int(bool(re.search(r"heparin|warfarin|apixaban|rivaroxaban|enoxaparin|dabigatran", txt))),
        "has_statin":    int(bool(re.search(r"atorvastatin|rosuvastatin|simvastatin|pravastatin|lovastatin", txt))),
        "has_bp_med":    int(bool(re.search(r"lisinopril|losartan|metoprolol|amlodipine|atenolol|hydrochlorothiazide|carvedilol|valsartan|olmesartan|propranolol", txt))),
        "has_steroid":   int(bool(re.search(r"prednisone|methylprednisolone|hydrocortisone|dexamethasone", txt))),
        "has_inhaler":   int(bool(re.search(r"albuterol|fluticasone|ipratropium|budesonide|salmeterol|tiotropium", txt))),
        "has_opioid":    int(bool(re.search(r"oxycodone|hydrocodone|morphine|fentanyl|tramadol|codeine", txt))),
        "has_diuretic":  int(bool(re.search(r"furosemide|bumetanide|spironolactone|torsemide", txt))),
    }


def select_model_name(has_demo, has_meds, has_vitals):
    if has_vitals:
        return "m4"
    if has_meds:
        return "m3"
    if has_demo:
        return "m2"
    return "m1"


def parse_optional_vital(value, label):
    """Parse a blank finite number while allowing unusual clinical values."""
    value = value.strip()
    if not value:
        return None, None

    numeric_pattern = r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$"
    if not re.fullmatch(numeric_pattern, value):
        return None, f"{label} must contain numbers only."

    try:
        number = float(value)
    except ValueError:
        return None, f"{label} must contain numbers only."

    if not math.isfinite(number):
        return None, f"{label} must be a finite number."
    return number, None


# ─────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────
def predict_triage(inputs):
    models = load_models()

    symptoms = inputs.get("symptoms", "").strip()
    age      = inputs.get("age")
    gender   = inputs.get("gender") or None
    race     = inputs.get("race") or None
    meds     = inputs.get("meds") or ""
    temp     = inputs.get("temp")
    hr       = inputs.get("hr")
    rr       = inputs.get("rr")
    spo2     = inputs.get("spo2")
    sbp      = inputs.get("sbp")
    dbp      = inputs.get("dbp")

    # Determine which model to use based on what user provided
    has_demo   = any([age is not None, gender, race])
    has_meds   = count_meds(meds) > 0
    has_vitals = any([temp is not None, hr is not None, rr is not None,
                      spo2 is not None, sbp is not None, dbp is not None])

    model_name = select_model_name(has_demo, has_meds, has_vitals)
    if model_name == "m4" and models.get("m5") is not None:
        model_name = "m5"
    model = models.get(model_name)
    if model is None:
        if model_name == "m1":
            message = "The text-only baseline model is unavailable."
        else:
            message = (
                f"Model {model_name.upper()} is unavailable in this environment. "
                "Install the XGBoost OpenMP runtime, then restart the app."
            )
        st.error(message)
        return None

    # Fill defaults so pipeline never crashes on NaN
    row = {
        "HPI": symptoms,
        "age": age if age is not None else 65,
        "gender": gender if gender else "Female",
        "race": race if race else "WHITE",
    }

    # Meds
    row["num_meds"] = count_meds(meds)
    row.update(extract_med_flags(meds))

    # Vitals + derived
    # The form accepts Fahrenheit, the unit the model was trained on.
    row["temp"] = temp if temp is not None else 98.6
    row["hr"]   = hr   if hr   is not None else 80
    row["rr"]   = rr   if rr   is not None else 16
    row["spo2"] = spo2 if spo2 is not None else 98
    row["sbp"]  = sbp  if sbp  is not None else 120
    row["dbp"]  = dbp  if dbp  is not None else 80

    row["map"]            = (row["sbp"] + 2 * row["dbp"]) / 3
    row["shock_index"]    = row["hr"] / row["sbp"] if row["sbp"] else 1.0
    row["pulse_pressure"] = row["sbp"] - row["dbp"]

    df_row = pd.DataFrame([row])

    # Predict using the tabular feature schema expected by M2-M5.
    try:
        if model_name == "m5":
            pred, proba = predict_m5(model, df_row)
            esi = int(pred[0])
            confidence = float(proba[0, esi - 1])
        else:
            raw_pred = int(model.predict(df_row)[0])
            proba = model.predict_proba(df_row)[0]
            confidence = float(max(proba))

            # Demo 2 pipelines (ColumnTransformer) use XGBoost with 0-indexed labels
            is_demo2 = "prep" in model.named_steps
            esi = raw_pred + 1 if is_demo2 else raw_pred
    except Exception as error:
        st.error(
            f"Model {model_name.upper()} could not process these inputs. "
            "Please check that the deployed model and scikit-learn versions match."
        )
        return None

    esi_to_app = {
        1: "emergency", 2: "emergency",
        3: "urgent_care", 4: "doctor", 5: "self_care",
    }

    model_labels = {
        "m1": "M1 — Baseline (Symptoms Only)",
        "m2": "M2 — + Demographics",
        "m3": "M3 — + Medical History",
        "m4": "M4 — Full Personalization",
        "m5": "M5 — Full Personalization + ESI 4",
    }
    if model_name == "m4" and os.path.exists("models/m5.pkl"):
        model_labels["m4"] += " (m5.pkl could not be loaded)"
    if model_name == "m5" and math.isinf(model["cutoff"]):
        model_labels["m5"] = "M5 — Full Personalization (class-weighted)"

    return {
        "triage_level":  esi_to_app.get(esi, "urgent_care"),
        "esi_score":     esi,
        "confidence":    confidence,
        "symptoms":      symptoms,
        "model_type":    model_labels[model_name],
        "model_name":    model_name,
    }


# ─────────────────────────────────────────────
# Input Form
# ─────────────────────────────────────────────
def render_form():
    st.markdown(
        """
        <div style="margin:.15rem 0 .65rem 0;">
          <div style="font-size:.72rem; text-transform:uppercase; letter-spacing:.12em;
                      color:#8492a6; font-weight:800;">Symptom intake</div>
          <div style="font-size:1.38rem; font-weight:800; color:#17243a; margin-top:.18rem;
                      ">Describe the situation</div>
          <div style="font-size:.9rem; color:#68758a; margin-top:.25rem;">
            Begin with symptoms. Optional details help personalize the result.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form(key="symptom_form", clear_on_submit=False):
        # ── Required: symptoms ──
        symptoms = st.text_area(
            "What symptoms are present? *",
            placeholder="Example: A sudden, severe headache with nausea and sensitivity to light...",
            height=145,
        )

        st.markdown(
            """
            <div style="font-size:.72rem; text-transform:uppercase; letter-spacing:.12em;
                        color:#8492a6; font-weight:800; margin:.85rem 0 -.15rem 0;
                        ">Optional context</div>
            """,
            unsafe_allow_html=True,
        )

        # ── Optional: demographics ──
        with st.expander("Patient details"):
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input(
                    "Age", min_value=0, max_value=120,
                    value=None, step=1,
                    help="Leave empty if you prefer not to say",
                )
            with c2:
                gender_choice = st.radio(
                    "Gender",
                    ["Prefer not to say", "Female", "Male", "Other"],
                    index=0,
                    horizontal=True,
                )
            race_choice = st.radio(
                "Race",
                ["Prefer not to say", "White", "Black", "Asian", "Hispanic", "Other"],
                index=0,
                horizontal=True,
            )

            gender = None if gender_choice == "Prefer not to say" else gender_choice
            race_map = {
                "White": "WHITE",
                "Black": "BLACK",
                "Asian": "ASIAN",
                "Hispanic": "HISPANIC",
                "Other": "OTHER",
            }
            race = None if race_choice == "Prefer not to say" else race_map[race_choice]

        # ── Optional: medical history ──
        with st.expander("Medication history"):
            meds = st.text_area(
                "Current medications",
                placeholder="Example:\nMetoprolol 50 mg daily\nAtorvastatin 20 mg",
                height=100,
            )

        # ── Optional: vitals ──
        with st.expander("Vital signs"):
            st.caption("Enter only values you know; blanks use neutral reference values.")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("<div style='height:2.35rem;display:flex;align-items:center;font-size:.84rem;'>Temperature (°F)</div>", unsafe_allow_html=True)
                temp = st.text_input("Temperature", label_visibility="collapsed", key="temperature_input")
                st.markdown("<div style='height:2.35rem;display:flex;align-items:center;font-size:.84rem;'>Heart rate (bpm)</div>", unsafe_allow_html=True)
                hr = st.text_input("Heart Rate", label_visibility="collapsed", key="heart_rate_input")
            with c2:
                st.markdown("<div style='height:2.35rem;display:flex;align-items:center;font-size:.84rem;'>Respiratory rate</div>", unsafe_allow_html=True)
                rr = st.text_input("Resp. Rate", label_visibility="collapsed", key="resp_rate_input")
                st.markdown("<div style='height:2.35rem;display:flex;align-items:center;font-size:.84rem;'>SpO₂ (%)</div>", unsafe_allow_html=True)
                spo2 = st.text_input("SpO₂", label_visibility="collapsed", key="spo2_input")
            with c3:
                st.markdown("<div style='height:2.35rem;display:flex;align-items:center;font-size:.84rem;'>Systolic BP</div>", unsafe_allow_html=True)
                sbp = st.text_input("Systolic BP", label_visibility="collapsed", key="sbp_input")
                st.markdown("<div style='height:2.35rem;display:flex;align-items:center;font-size:.84rem;'>Diastolic BP</div>", unsafe_allow_html=True)
                dbp = st.text_input("Diastolic BP", label_visibility="collapsed", key="dbp_input")

        submitted = st.form_submit_button(
            "Analyze & recommend  →",
            type="primary",
            use_container_width=True,
        )

        if submitted:
            if not symptoms.strip():
                st.error("Please describe your symptoms before submitting.")
            else:
                temp, temp_error = parse_optional_vital(temp, "Temperature")
                hr, hr_error = parse_optional_vital(hr, "Heart rate")
                rr, rr_error = parse_optional_vital(rr, "Respiratory rate")
                spo2, spo2_error = parse_optional_vital(spo2, "SpO₂")
                sbp, sbp_error = parse_optional_vital(sbp, "Systolic blood pressure")
                dbp, dbp_error = parse_optional_vital(dbp, "Diastolic blood pressure")
                vital_errors = [
                    error for error in [
                        temp_error, hr_error, rr_error,
                        spo2_error, sbp_error, dbp_error,
                    ] if error
                ]
                if vital_errors:
                    st.error("Please fix the vital signs: " + " ".join(vital_errors))
                    return

                inputs = {
                    "symptoms": symptoms.strip(),
                    "age": age, "gender": gender, "race": race,
                    "meds": meds,
                    "temp": temp, "hr": hr, "rr": rr,
                    "spo2": spo2, "sbp": sbp, "dbp": dbp,
                }
                prediction = predict_triage(inputs)
                if prediction:
                    prediction["timestamp"] = datetime.now().strftime("%H:%M:%S")
                    st.session_state.prediction = prediction
                    st.session_state.submission_count += 1
                    st.rerun()


# ─────────────────────────────────────────────
# Results
# ─────────────────────────────────────────────
def render_results(prediction, submission_count):
    st.markdown(
        """
        <div style="margin:.15rem 0 .65rem 0;">
          <div style="font-size:.72rem;text-transform:uppercase;letter-spacing:.12em;
                      color:#8492a6;font-weight:800;">Clinical review</div>
          <div style="font-size:1.38rem;font-weight:800;color:#17243a;margin-top:.18rem;
                      ">Triage recommendation</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not prediction:
        st.markdown(
            """
            <div style="min-height:390px;border:1.5px dashed #ccd8e5;border-radius:16px;
                        background:rgba(255,255,255,.72);display:flex;align-items:center;
                        justify-content:center;text-align:center;padding:2rem;">
              <div>
                <div style="width:58px;height:58px;border-radius:18px;margin:0 auto 1rem;
                            background:#edf5f7;color:#1d5e7a;font-size:1.75rem;
                            display:flex;align-items:center;justify-content:center;">⌁</div>
                <div style="font-size:1.05rem;font-weight:800;color:#2f4057;">Ready for a new assessment</div>
                <div style="max-width:270px;margin:.45rem auto 0;color:#7a8798;
                            font-size:.88rem;line-height:1.55;">
                  Describe the symptoms and submit the form to generate a triage recommendation.
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    triage_levels = {
        "self_care": {"label": "Self-Care", "advice": "Manage at home and monitor symptoms.", "color": "#239b78", "soft": "#edf8f4", "icon": "✓"},
        "doctor": {"label": "See a Doctor", "advice": "Schedule an appointment with a qualified provider.", "color": "#b58416", "soft": "#fff8e5", "icon": "!"},
        "urgent_care": {"label": "Urgent Care", "advice": "Seek an in-person clinical evaluation within 24 hours.", "color": "#dd741f", "soft": "#fff3e8", "icon": "!"},
        "emergency": {"label": "Emergency", "advice": "Seek emergency medical care immediately.", "color": "#d84d4d", "soft": "#fff0f0", "icon": "!"},
    }

    urgency_names = {1: "Immediate", 2: "High", 3: "Moderate", 4: "Low", 5: "Very Low"}
    level = prediction.get("triage_level", "urgent_care")
    info = triage_levels[level]
    esi = prediction.get("esi_score", 3)
    urgency = urgency_names.get(esi, "Moderate")
    confidence = prediction.get("confidence", 0.0)

    st.markdown(
        f"""
        <div style="border:1px solid {info['color']}33;background:{info['soft']};border-radius:16px;
                    padding:1.25rem 1.35rem;margin-bottom:.75rem;box-shadow:0 8px 22px rgba(31,54,78,.05);">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:1rem;">
            <div style="display:flex;align-items:center;gap:.85rem;">
              <div style="width:46px;height:46px;border-radius:14px;background:{info['color']};color:white;
                          display:flex;align-items:center;justify-content:center;font-size:1.35rem;font-weight:900;
                          ">{info['icon']}</div>
              <div>
                <div style="font-size:.72rem;text-transform:uppercase;letter-spacing:.11em;
                            color:{info['color']};font-weight:850;">Recommended level</div>
                <div style="font-size:1.55rem;font-weight:850;color:#17243a;margin-top:.12rem;">{info['label']}</div>
              </div>
            </div>
            <div style="border:1px solid {info['color']}55;border-radius:999px;padding:.38rem .65rem;
                        color:{info['color']};font-size:.76rem;font-weight:850;white-space:nowrap;">ESI {esi}</div>
          </div>
          <div style="margin-top:.85rem;color:#536276;font-size:.92rem;line-height:1.55;">{info['advice']}</div>
        </div>
        <div style="color:#2f9b72;font-size:.78rem;font-weight:750;margin:.15rem 0 .7rem;
                    ">● Assessment #{submission_count} · {prediction.get('timestamp', '')}</div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div style="background:white;border:1px solid #dde5ee;border-radius:12px;padding:.85rem 1rem;
                        height:92px;">
              <div style="font-size:.7rem;text-transform:uppercase;letter-spacing:.1em;color:#8492a6;font-weight:800;">Urgency</div>
              <div style="font-size:1.22rem;font-weight:850;color:{info['color']};margin-top:.35rem;">{urgency}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div style="background:white;border:1px solid #dde5ee;border-radius:12px;padding:.85rem 1rem;
                        height:92px;">
              <div style="font-size:.7rem;text-transform:uppercase;letter-spacing:.1em;color:#8492a6;font-weight:800;">Model confidence</div>
              <div style="font-size:1.22rem;font-weight:850;color:#17243a;margin-top:.35rem;">{confidence:.0%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div style="margin-top:.75rem;padding:.72rem .82rem;background:#eef5f7;border:1px solid #dceaf0;
                    border-radius:10px;font-size:.82rem;color:#4d6172;">
          <span style="font-weight:850;color:#183b56;">Model:</span> {prediction.get('model_type', 'M1 — Baseline')}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Educational expander ──
    with st.expander("ℹ️ What do these levels mean?"):
        st.markdown(
            """
            **How we classify urgency**

            | Level | Urgency | What it means |
            |---|---|---|
            | 🔴 | Immediate | Life-threatening — needs care right now |
            | 🔴 | High | Potentially serious — go to the ER |
            | 🟠 | Moderate | See a provider within 24 hours |
            | 🟡 | Low | Schedule a doctor's appointment |
            | 🟢 | Very Low | Manage at home with self-care |

            **About personalization:** The model used depends on how much
            information you provide. Adding patient details, medical history,
            or vitals enables a more personalized recommendation.
            """
        )

    st.warning(
        "⚠️ **Disclaimer:** This app is for research purposes only. "
        "It is not a substitute for professional medical advice."
    )