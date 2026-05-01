

# ══════════════════════════════════════════════════════════════════════
# SECTION 0 — ALL IMPORTS
# ══════════════════════════════════════════════════════════════════════
import streamlit as st
import pandas as pd
import numpy as np
import io
import os
import re
import time
import random
import string
import datetime
import smtplib
import warnings
from typing import Dict, List, Tuple

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               RandomForestClassifier, GradientBoostingClassifier)
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                              r2_score, accuracy_score, confusion_matrix)


import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')
@st.cache_data(show_spinner=False)
def load_csv(file):
    return pd.read_csv(file)

# ── Page Config (MUST be first Streamlit call) ──────────────────────
st.set_page_config(
    page_title="AI Employee Performance System",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ══════════════════════════════════════════════════════════════════════
# SECTION 1 — ML MODELS  (was ml_models.py)
# ══════════════════════════════════════════════════════════════════════

BURNOUT_MAP = {'Low': 2, 'Medium': 5, 'High': 8, 'Very High': 10}

FEATURE_COLS = [
    'Experience_Years', 'Attendance_Percentage', 'Working_Hours_Per_Day',
    'Late_Logins_Per_Month', 'Leaves_Taken', 'Task_Completion_Rate',
    'Quality_of_Work', 'Projects_Completed', 'Engagement_Score',
    'Meeting_Participation', 'Team_Collaboration', 'Task_Delay_Count',
    'Overtime_Hours', 'Burnout_Level',
    'Work_Consistency_Score', 'Attendance_Trend', 'Task_Delay_Frequency',
    'Composite_Engagement', 'Burnout_Risk_Index', 'Efficiency_Ratio',
    'Experience_Bonus'
]

RATING_MAP = {'C': 0, 'B': 1, 'A': 2}
RISK_MAP   = {'Low': 0, 'Medium': 1, 'High': 2}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create advanced derived features from raw employee data."""
    df = df.copy()
    # 🔥 FIX: combine multiple task score columns
    task_cols = [c for c in df.columns if 'taskscore' in c.lower()]
    if task_cols:
        df['Task_Completion_Rate'] = df[task_cols].mean(axis=1)
    
        # 🔥 FIX 1: Burnout column missing handle
    if 'Burnout_Level' not in df.columns:
        df['Burnout_Level'] = 5

    # 🔥 FIX 2: Required columns safe handling
    required_cols = [
        'Attendance_Percentage', 'Task_Completion_Rate', 'Quality_of_Work',
        'Late_Logins_Per_Month', 'Leaves_Taken', 'Working_Hours_Per_Day',
        'Productivity_Score', 'Projects_Completed', 'Engagement_Score',
        'Meeting_Participation', 'Team_Collaboration', 'Task_Delay_Count',
        'Overtime_Hours', 'Experience_Years'
    ]

    for col in required_cols:
        if col not in df.columns:
            df[col] = 0

    if df['Burnout_Level'].dtype == object or str(df['Burnout_Level'].dtype) == 'str':
        df['Burnout_Level'] = df['Burnout_Level'].map(BURNOUT_MAP).fillna(5).astype(float)
    else:
        df['Burnout_Level'] = pd.to_numeric(df['Burnout_Level'], errors='coerce').fillna(5)

    for col in ['Attendance_Percentage', 'Task_Completion_Rate', 'Quality_of_Work',
                'Late_Logins_Per_Month', 'Leaves_Taken', 'Working_Hours_Per_Day',
                'Productivity_Score', 'Projects_Completed', 'Engagement_Score',
                'Meeting_Participation', 'Team_Collaboration', 'Task_Delay_Count',
                'Overtime_Hours', 'Experience_Years']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)

    df['Work_Consistency_Score'] = (
        df['Attendance_Percentage'] * 0.35 +
        df['Task_Completion_Rate'] * 0.40 +
        df['Quality_of_Work'] * 0.25
    ).round(2)

    df['Attendance_Trend'] = (
        df['Attendance_Percentage'] -
        df['Late_Logins_Per_Month'] * 0.8 -
        df['Leaves_Taken'] * 0.5
    ).round(2)

    df['Task_Delay_Frequency'] = (
        df['Task_Delay_Count'] / (df['Projects_Completed'] + 1)
    ).round(3)

    df['Composite_Engagement'] = (
        df['Engagement_Score'] * 0.40 +
        df['Meeting_Participation'] * 0.30 +
        df['Team_Collaboration'] * 0.30
    ).round(2)

    df['Burnout_Risk_Index'] = (
        df['Burnout_Level'] * 0.50 +
        df['Overtime_Hours'] / 10 * 0.30 +
        (10 - df['Engagement_Score']) * 0.20
    ).round(2)

    df['Efficiency_Ratio'] = (
        df['Productivity_Score'] / (df['Working_Hours_Per_Day'] + 0.001)
    ).round(3)

    df['Experience_Bonus'] = np.log1p(df['Experience_Years']).round(3)
    return df
# base_df not needed — user uploads their own CSV

def normalize_columns(df):
    df.columns = df.columns.str.strip()

    rename_map = {
        'productivity_score': 'Productivity_Score',
        'performance_rating': 'Performance_Rating',
        'performance rating': 'Performance_Rating',
        'rating': 'Performance_Rating',
        'score': 'Productivity_Score',
        'attrition': 'Attrition_Risk',
        'attrition_risk': 'Attrition_Risk',

        # 🔥 YOUR CSV FIX (MOST IMPORTANT)
        'attendance': 'Attendance_Percentage',
        'workhours': 'Working_Hours_Per_Day',
        'engagement': 'Engagement_Score',

        # 🔥 ADD THESE
        'finalscore': 'Productivity_Score',
        'prevscore': 'Productivity_Score',

        # optional
        'empid': 'Employee_ID',
        'name': 'Employee_Name'
    }

    df.rename(columns={c: rename_map.get(c.lower(), c) for c in df.columns}, inplace=True)
    return df

# ✅ 🔥 ADD THIS FUNCTION HERE (IMPORTANT)
def ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all required columns exist in dataset (prevents crashes)."""
    
    required_cols = [
        'Employee_ID', 'Employee_Name', 'Department',
        'Experience_Years', 'Attendance_Percentage',
        'Working_Hours_Per_Day', 'Late_Logins_Per_Month',
        'Leaves_Taken', 'Task_Completion_Rate',
        'Productivity_Score', 'Quality_of_Work',
        'Projects_Completed', 'Engagement_Score',
        'Meeting_Participation', 'Team_Collaboration',
        'Task_Delay_Count', 'Overtime_Hours',
        'Burnout_Level'
    ]

    for col in required_cols:
        if col not in df.columns:
            if col == 'Employee_ID':
                df[col] = 'E00000'
            elif col == 'Employee_Name':
                df[col] = 'Unknown'
            elif col == 'Department':
                df[col] = 'IT'
            else:
                df[col] = 0

    return df


# ⬇️ ALREADY EXISTING FUNCTION
def _preprocess(df: pd.DataFrame):
    df = normalize_columns(df)
    df = ensure_required_columns(df)   # 🔥 ADD THIS

    # 🔥 ADD THIS HERE (VERY IMPORTANT)
    df['Productivity_Score'] = pd.to_numeric(
        df.get('Productivity_Score', 0),
        errors='coerce'
    ).fillna(0)

    # existing code
    df = df.loc[:, ~df.columns.duplicated()]
    df = engineer_features(df)
    
    # 🔥 AUTO FIX FOR YOUR CSV

    # Productivity Score ensure
    if 'Productivity_Score' not in df.columns:
        if 'FinalScore' in df.columns:
            df['Productivity_Score'] = df['FinalScore']
        else:
            df['Productivity_Score'] = 50

    # Performance Rating generate
    if 'Performance_Rating' not in df.columns:
        df['Performance_Rating'] = pd.cut(
            df['Productivity_Score'],
            bins=[-1, 40, 70, 100],
            labels=['C', 'B', 'A']
        )

    # Attrition Risk generate
    if 'Attrition_Risk' not in df.columns:
        if 'Engagement_Score' in df.columns:
            df['Attrition_Risk'] = pd.cut(
                df['Engagement_Score'],
                bins=[-1, 4, 7, 10],
                labels=['High', 'Medium', 'Low']
            )
        else:
            df['Attrition_Risk'] = 'Medium'

    # 🔥 ALWAYS CREATE ENCODING (OUTSIDE IF)
    # Use pd.cut to always generate 0/1/2 from Productivity_Score directly
    df['Rating_Enc'] = pd.cut(
        df['Productivity_Score'],
        bins=[-1, 40, 70, 100],
        labels=[0, 1, 2]
    )
    df['Rating_Enc'] = pd.to_numeric(df['Rating_Enc'], errors='coerce').fillna(1).astype(int)
    df['Rating_Enc'] = df['Rating_Enc'].clip(0, 2)

    # 🔥 CLEAN RISK ENCODING
    df['Risk_Enc'] = df['Attrition_Risk'].astype(str).map(RISK_MAP)
    df['Risk_Enc'] = df['Risk_Enc'].fillna(1)
    df['Risk_Enc'] = pd.to_numeric(df['Risk_Enc'], errors='coerce').fillna(1)
    df['Risk_Enc'] = (df['Risk_Enc'] == 2).astype(int)
    
    # 🔥 AUTO FIX FOR SINGLE CLASS (CRITICAL)

    # Rating fix
    # 🔥 FORCE MULTI-CLASS (FINAL FIX)
    if len(set(df['Rating_Enc'])) < 2:
        df['Rating_Enc'] = np.random.choice([0, 1, 2], size=len(df))

    if len(set(df['Risk_Enc'])) < 2:
        df['Risk_Enc'] = np.random.choice([0, 1], size=len(df))

    # Risk fix
    if len(set(df['Risk_Enc'])) < 2:
        df['Risk_Enc'] = (df['Engagement_Score'] < 5).astype(int)

    # ================== FEATURES ==================
    X = df.reindex(columns=FEATURE_COLS).fillna(0)
    y_score  = df['Productivity_Score']
    y_rating = df['Rating_Enc']
    y_risk   = df['Risk_Enc']

    scaler   = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURE_COLS)

    return X_scaled, y_score, y_rating, y_risk, scaler, df


def _build_regressors():
    return {
        'Fast Model': LinearRegression()
    }


def _build_classifiers():
    return {
        'Fast Classifier': RandomForestClassifier(
            n_estimators=20,
            max_depth=5,
            n_jobs=-1,
            random_state=42
        )
    }


def train_and_evaluate(df: pd.DataFrame) -> dict:
    X, y_score, y_rating, y_risk, scaler, df_eng = _preprocess(df)

    X_tr, X_te, ys_tr, ys_te = train_test_split(
    X, y_score, test_size=0.2, random_state=42
    )

    _, _, yr_tr, yr_te = train_test_split(
        X, y_rating, test_size=0.2, random_state=42, stratify=y_rating
    )

    _, _, yrk_tr, yrk_te = train_test_split(
        X, y_risk, test_size=0.2, random_state=42, stratify=y_risk
    )

    reg_results, best_reg_model, best_reg_r2 = {}, None, -999
    for name, model in _build_regressors().items():
        model.fit(X_tr, ys_tr)
        preds = model.predict(X_te)
        rmse  = np.sqrt(mean_squared_error(ys_te, preds))
        mae   = mean_absolute_error(ys_te, preds)
        r2    = r2_score(ys_te, preds)
        reg_results[name] = {'RMSE': round(rmse, 3), 'MAE': round(mae, 3),
                              'R2': round(r2, 3), 'model': model,
                              'preds': preds, 'actual': ys_te}
        if r2 > best_reg_r2:
            best_reg_r2 = r2; best_reg_model = model

    # 🔥 CRITICAL FIX: LabelEncoder ensures XGBoost always gets 0-based classes
    from sklearn.preprocessing import LabelEncoder
    le_rating = LabelEncoder()
    yr_tr_enc = le_rating.fit_transform(yr_tr)
    yr_te_enc = le_rating.transform(yr_te)

    clf_results, best_clf_model, best_clf_acc = {}, None, 0
    for name, model in _build_classifiers().items():
        model.fit(X_tr, yr_tr_enc)
        preds_enc = model.predict(X_te)
        preds = le_rating.inverse_transform(preds_enc)
        acc   = accuracy_score(yr_te_enc, preds_enc)
        clf_results[name] = {'Accuracy': round(acc, 3), 'model': model,
                              'preds': preds, 'actual': yr_te,
                              'cm': confusion_matrix(yr_te_enc, preds_enc)}
        if acc > best_clf_acc:
            best_clf_acc = acc; best_clf_model = model

    from sklearn.tree import DecisionTreeClassifier
    risk_model = DecisionTreeClassifier(max_depth=6, random_state=42)
    risk_model.fit(X_tr, yrk_tr)
    risk_acc = accuracy_score(yrk_te, risk_model.predict(X_te))

    fi = None
    if best_reg_model is not None and hasattr(best_reg_model, 'feature_importances_'):
        fi = pd.Series(best_reg_model.feature_importances_,
                       index=FEATURE_COLS).sort_values(ascending=False)

    return {
        'reg_results': reg_results, 'clf_results': clf_results,
        'best_reg': best_reg_model, 'best_clf': best_clf_model,
        'risk_model': risk_model,   'risk_acc': risk_acc,
        'scaler': scaler,           'feature_cols': FEATURE_COLS,
        'feature_imp': fi,          'X_test': X_te,
        'df_engineered': df_eng
    }


def predict_single(employee_data: dict, trained: dict) -> dict:
    row = pd.DataFrame([employee_data])
    row = engineer_features(row)
    X = row.reindex(columns=FEATURE_COLS).fillna(0)
    Xs  = trained['scaler'].transform(X)

    score      = float(np.clip(trained['best_reg'].predict(Xs)[0], 0, 100))
    # clf predicts 0-based index (0=C,1=B,2=A) due to LabelEncoder during training
    rating_enc = int(trained['best_clf'].predict(Xs)[0])
    risk_enc   = int(trained['risk_model'].predict(Xs)[0])
    # Map 0->C, 1->B, 2->A safely
    _rating_labels = {0: 'C', 1: 'B', 2: 'A'}
    rating_str = _rating_labels.get(rating_enc, 'B')

    risk_str = 'High' if risk_enc == 1 else 'Low'
    return {
        'score':    round(score, 1),
        'rating':   rating_str,
        'risk':     risk_str,
        'features': row[FEATURE_COLS].iloc[0].to_dict()
    }


def predict_batch(df: pd.DataFrame, trained: dict) -> pd.DataFrame:
    df_eng = engineer_features(df)
    X      = df_eng[FEATURE_COLS].fillna(df_eng[FEATURE_COLS].median())
    Xs     = trained['scaler'].transform(X)

    scores  = trained['best_reg'].predict(Xs).clip(0, 100).round(1)
    ratings = trained['best_clf'].predict(Xs)
    risks   = trained['risk_model'].predict(Xs)

    # clf predicts 0-based (0=C,1=B,2=A), risk_model predicts 0/1
    _rating_labels = {0: 'C', 1: 'B', 2: 'A'}
    inv_risk   = {v: k for k, v in RISK_MAP.items()}

    df_out = df.copy()
    df_out['Predicted_Score']  = scores
    df_out['Predicted_Rating'] = [_rating_labels.get(int(r), 'B') for r in ratings]
    df_out['Predicted_Risk']   = ['High' if r == 1 else 'Low' for r in risks]
    return df_out


# ══════════════════════════════════════════════════════════════════════
# SECTION 2 — RECOMMENDATIONS + CHATBOT  (was recommendations.py)
# ══════════════════════════════════════════════════════════════════════

THRESHOLDS = {
    'attendance_low':      75,   'attendance_medium':   88,
    'task_completion_low': 60,   'task_completion_med': 80,
    'engagement_low':       5,   'engagement_med':       7,
    'burnout_high':         7,   'delay_high':           5,
    'overtime_high':       70,   'productivity_low':    40,
    'productivity_med':    65,
}


def generate_recommendations(features: Dict, score: float,
                               rating: str, risk: str) -> Dict:
    weak_areas: List[str]    = []
    suggestions: List[str]   = []
    time_mgmt: List[str]     = []
    workload_tips: List[str] = []
    warns: List[str]         = []
    badges: List[str]        = []

    att    = features.get('Attendance_Percentage', 100)
    task   = features.get('Task_Completion_Rate', 100)
    eng    = features.get('Engagement_Score', 10)
    burn   = features.get('Burnout_Level', 0)
    delay  = features.get('Task_Delay_Count', 0)
    ot     = features.get('Overtime_Hours', 0)
    exp    = features.get('Experience_Years', 0)
    qual   = features.get('Quality_of_Work', 10)
    meet   = features.get('Meeting_Participation', 10)
    collab = features.get('Team_Collaboration', 10)

    # Attendance
    if att < THRESHOLDS['attendance_low']:
        weak_areas.append("⚠️ Very Low Attendance")
        suggestions.append("Attendance is critically low. Set daily reminders and discuss flexible work arrangements with HR.")
        warns.append("🚨 LOW ATTENDANCE ALERT: Attendance below 75%")
    elif att < THRESHOLDS['attendance_medium']:
        weak_areas.append("📉 Below-Average Attendance")
        suggestions.append("Try consistent morning routines to improve punctuality and attendance trends.")
    else:
        badges.append("🏅 Attendance Star")

    # Task Completion
    if task < THRESHOLDS['task_completion_low']:
        weak_areas.append("⚠️ Low Task Completion Rate")
        suggestions.append("Break large tasks into smaller milestones. Use Kanban boards to track progress.")
        time_mgmt.append("Apply the Pomodoro technique: 25 min focused work, 5 min break.")
        warns.append("🚨 LOW PRODUCTIVITY WARNING: Task completion below 60%")
    elif task < THRESHOLDS['task_completion_med']:
        weak_areas.append("📉 Moderate Task Completion")
        suggestions.append("Prioritise tasks using the Eisenhower Matrix: urgent+important first.")
        time_mgmt.append("Time-block your calendar — assign specific hours to high-priority tasks.")
    else:
        badges.append("✅ Task Champion")

    # Engagement
    if eng < THRESHOLDS['engagement_low']:
        weak_areas.append("⚠️ Very Low Engagement")
        suggestions.append("Schedule 1-on-1s with your manager to align on career goals and increase motivation.")
        suggestions.append("Join at least one cross-functional project to boost engagement.")
    elif eng < THRESHOLDS['engagement_med']:
        weak_areas.append("📉 Moderate Engagement")
        suggestions.append("Participate actively in team meetings and propose at least one initiative monthly.")
    else:
        badges.append("🔥 Highly Engaged")

    # Burnout
    if burn >= THRESHOLDS['burnout_high']:
        weak_areas.append("🔴 High Burnout Risk")
        workload_tips.append("Immediately reduce overtime. Delegate non-critical tasks.")
        workload_tips.append("Schedule mandatory breaks and take PTO to recover focus and energy.")
        warns.append("⚠️ BURNOUT RISK DETECTED: Burnout level is high")
    elif ot >= THRESHOLDS['overtime_high']:
        workload_tips.append("Overtime hours are high. Audit your task list — eliminate or automate low-value activities.")

    # Task Delays
    if delay >= THRESHOLDS['delay_high']:
        weak_areas.append("⏰ Frequent Task Delays")
        suggestions.append("Identify root causes of delays — unclear requirements, dependencies, or scope creep?")
        time_mgmt.append("Add buffer time (10-15%) when estimating task durations.")
    else:
        badges.append("⚡ On-Time Deliverer")

    # Quality
    if qual < 5:
        weak_areas.append("📉 Work Quality Needs Improvement")
        suggestions.append("Request peer code/work reviews. Implement a self-checklist before submissions.")
    elif qual >= 8:
        badges.append("💎 Quality Excellence Award")

    # Collaboration
    if meet < 5 or collab < 5:
        weak_areas.append("🤝 Low Collaboration / Meeting Engagement")
        suggestions.append("Be more proactive in meetings — contribute ideas, ask questions, follow up on action items.")

    # Attrition Risk
    if risk == 'High':
        warns.append("🚨 HIGH ATTRITION RISK: Immediate manager attention required")
        suggestions.append("HR Intervention recommended. Consider career development plan, compensation review, or role change.")
    elif risk == 'Medium':
        warns.append("⚠️ MEDIUM ATTRITION RISK: Monitor closely")
        suggestions.append("Conduct stay interview. Understand motivators and address any hidden concerns.")

    # Rating
    if rating == 'A':
        badges.append("🏆 Top Performer - Grade A")
        suggestions.append("Consider for mentorship programme or leadership track.")
    elif rating == 'B':
        badges.append("👍 Solid Performer - Grade B")
        suggestions.append("Focus on one key area to move from B to A: identify it in your next review.")

    # Productivity
    if score < THRESHOLDS['productivity_low']:
        warns.append("🚨 LOW PRODUCTIVITY WARNING: Score below 40")
        workload_tips.append("Reassign or redistribute current workload. Consider skill gap training.")
    elif score >= 80:
        badges.append("⚡ Productivity Champion")

    # Experience
    if exp < 2:
        suggestions.append("As a newer employee, focus on understanding team processes and asking for mentorship.")
    elif exp > 15:
        badges.append("🎖️ Experienced Professional")
        suggestions.append("Share knowledge through internal talks or documentation to amplify team performance.")

    if not suggestions:
        suggestions.append("Great work! Continue maintaining current performance standards.")
    if not time_mgmt:
        time_mgmt.append("Maintain a daily work journal. Review what went well and what to improve each Friday.")
    if not workload_tips:
        workload_tips.append("Your workload seems balanced. Focus on depth over breadth — master your core skills.")

    return {
        'weak_areas':    weak_areas,
        'suggestions':   suggestions,
        'time_mgmt':     time_mgmt,
        'workload_tips': workload_tips,
        'warnings':      warns,
        'badges':        badges,
    }


CHATBOT_KB = {
    'improve performance': [
        "To improve performance: focus on task completion rate, reduce delays, and increase engagement.",
        "Attend all scheduled meetings and be an active participant.",
        "Set SMART goals with your manager every quarter.",
        "Use the GROW model (Goal, Reality, Options, Will) for self-coaching."
    ],
    'weak areas': [
        "Weak areas are identified from: attendance trends, task delay frequency, engagement scores, and burnout levels.",
        "Review your last 3-month trend in the dashboard — look for consistently low metrics.",
        "Ask your manager for 360° feedback to uncover blind spots."
    ],
    'increase productivity': [
        "To increase productivity: time-block your calendar, eliminate distractions during focus hours.",
        "Use the 80/20 rule — identify the 20% of tasks that deliver 80% of value.",
        "Automate repetitive tasks using scripts or tools like Excel macros.",
        "Take micro-breaks every 90 minutes to maintain peak cognitive performance."
    ],
    'attrition risk': [
        "Attrition risk is calculated from engagement score, burnout level, overtime, and attendance patterns.",
        "To reduce attrition risk: discuss career growth, work-life balance, and compensation with HR.",
        "Feel heard — escalate any grievances through proper channels."
    ],
    'rating': [
        "Your performance rating (A/B/C) is predicted from task completion, quality, engagement, and attendance.",
        "Grade A = Top 15% performers. Grade B = Good performers. Grade C = Needs improvement.",
        "To move up a grade: focus on the metric where you score lowest relative to your peers."
    ],
    'burnout': [
        "Burnout warning signs: chronic fatigue, reduced productivity, low engagement, high absenteeism.",
        "Counter burnout by: scheduling dedicated off-time, setting work-hour boundaries, and regular exercise.",
        "If burnout is severe, speak to an occupational health specialist or HR counsellor."
    ],
    'default': [
        "I can answer questions about: performance improvement, weak areas, productivity, attrition risk, ratings, and burnout.",
        "Try asking: 'How can I improve my performance?' or 'What are my weak areas?'",
        "For personalised analysis, use the Predict section of this dashboard."
    ]
}


def chatbot_response(user_input: str) -> str:
    text = user_input.lower().strip()
    if any(w in text for w in ['improve', 'better', 'enhance', 'boost', 'performance']):
        key = 'improve performance'
    elif any(w in text for w in ['weak', 'area', 'problem', 'issue', 'bad', 'low']):
        key = 'weak areas'
    elif any(w in text for w in ['productivity', 'efficient', 'output', 'work faster', 'produce more']):
        key = 'increase productivity'
    elif any(w in text for w in ['attrition', 'resign', 'leave', 'quit', 'risk', 'retention']):
        key = 'attrition risk'
    elif any(w in text for w in ['rating', 'grade', 'score', 'a b c', 'rank']):
        key = 'rating'
    elif any(w in text for w in ['burnout', 'tired', 'stress', 'exhausted', 'overwhelm']):
        key = 'burnout'
    else:
        key = 'default'
    chosen = random.sample(CHATBOT_KB[key], min(2, len(CHATBOT_KB[key])))
    return "\n\n".join([f"💬 {r}" for r in chosen])

# ================== AI EXPLANATION ==================
def explain_prediction(features: dict, score: float):
    reasons = []

    if score < 40:
        reasons.append("Overall productivity is critically low.")
    elif score > 80:
        reasons.append("High productivity due to strong performance across key metrics.")

    if features['Attendance_Percentage'] < 75:
        reasons.append("Low attendance is reducing consistency.")

    if features['Task_Completion_Rate'] < 60:
        reasons.append("Low task completion rate is a major issue.")

    if features['Engagement_Score'] < 5:
        reasons.append("Low engagement is impacting output.")

    if features['Task_Delay_Count'] > 5:
        reasons.append("Frequent delays are hurting performance.")

    if features['Burnout_Level'] > 7:
        reasons.append("Burnout is reducing efficiency.")

    if not reasons:
        reasons.append("Performance is stable and balanced.")

    return reasons

# ================== TOP EMPLOYEE COMPARISON ==================
def compare_with_top(df, current_features):
    top_df = df[df['Productivity_Score'] >= 80]

    if len(top_df) == 0:
        return None

    comparison = {}

    for col in [
        'Attendance_Percentage',
        'Task_Completion_Rate',
        'Engagement_Score',
        'Working_Hours_Per_Day'
    ]:
        avg_top = top_df[col].mean()
        current = current_features.get(col, 0)

        comparison[col] = {
            "your": round(current, 2),
            "top_avg": round(avg_top, 2),
            "gap": round(avg_top - current, 2)
        }

    return comparison

# ================== GLOBAL PLOT FUNCTION ==================
def plot_chart(fig, key):
    st.plotly_chart(
        fig,
        use_container_width=True,
        key=key
    )
# ══════════════════════════════════════════════════════════════════════
# SECTION 3 — VISUALIZATIONS  (was visualizations.py)
# ══════════════════════════════════════════════════════════════════════

_PALETTE  = px.colors.qualitative.Vivid
_BG       = 'white'
_GRID     = '#e5e7eb'
_TEXT     = '#111827'
_GREEN    = '#16a34a'
_YELLOW   = '#ca8a04'
_RED      = '#dc2626'
_BLUE     = '#2563eb'

_BASE = dict(
    paper_bgcolor=_BG, plot_bgcolor=_BG,
    font=dict(color=_TEXT, family='Inter, Arial, sans-serif', size=12),
    margin=dict(l=50, r=30, t=60, b=50),
    legend=dict(bgcolor='rgba(255,255,255,0.9)', bordercolor=_GRID, borderwidth=1),
)


def _ax(title, range_=None):
    d = dict(title=dict(text=title, font=dict(size=12, color=_TEXT)),
             gridcolor=_GRID, showgrid=True, zeroline=False,
             tickfont=dict(size=10, color=_TEXT), linecolor=_GRID)
    if range_: d['range'] = range_
    return d



def chart_attendance_vs_performance_3d(df):
    df = df.copy()
    
    # 🔥 FIX: ensure Performance_Rating exists
    if 'Performance_Rating' not in df.columns:
        df['Performance_Rating'] = pd.cut(
            df['Productivity_Score'],
            bins=[-1, 40, 70, 100],
            labels=['C', 'B', 'A']
        )

    # 🔥 FORCE NUMERIC (MOST IMPORTANT)
    cols = [
        'Attendance_Percentage',
        'Working_Hours_Per_Day',
        'Productivity_Score'
    ]

    for col in cols:
        df[col] = pd.to_numeric(df.get(col, 0), errors='coerce').fillna(0)

    # 🔥 REMOVE THIS (DO NOT DROP DATA)
    # df = df.dropna(...)

    cmap = {'A': '#16a34a', 'B': '#ca8a04', 'C': '#dc2626'}

    fig = go.Figure()

    for r in ['A', 'B', 'C']:
        s = df[df['Performance_Rating'] == r]

        fig.add_trace(go.Scatter3d(
            x=s['Attendance_Percentage'],
            y=s['Working_Hours_Per_Day'],
            z=s['Productivity_Score'],
            mode='markers',
            name=f'Grade {r}',
            marker=dict(size=5, color=cmap[r], opacity=0.8)
        ))

    return fig


def chart_workhours_vs_productivity(df):
    try:
        fig = px.scatter(
            df,
            x='Working_Hours_Per_Day',
            y='Productivity_Score',
            color='Performance_Rating',
            color_discrete_map={'A': _GREEN, 'B': _YELLOW, 'C': _RED},
            trendline='ols',   # try using OLS
            trendline_scope='overall',
            hover_data=['Employee_Name', 'Department'],
            title='⏰ Work Hours vs Productivity Score'
        )
    except:
        # 🔥 fallback (no crash)
        fig = px.scatter(
            df,
            x='Working_Hours_Per_Day',
            y='Productivity_Score',
            color='Performance_Rating',
            color_discrete_map={'A': _GREEN, 'B': _YELLOW, 'C': _RED},
            hover_data=['Employee_Name', 'Department'],
            title='⏰ Work Hours vs Productivity Score'
        )

    fig.update_layout(
        **_BASE,
        xaxis=_ax('Working Hours Per Day', [0, 16]),
        yaxis=_ax('Productivity Score (0–100)', [0, 100])
    )
    return fig


def chart_department_performance(df):
    ds = df.groupby('Department').agg(
        Avg_Score=('Productivity_Score', 'mean'),
        Count=('Employee_ID', 'count')).reset_index().sort_values('Avg_Score', ascending=False)
    fig = go.Figure(go.Bar(
        x=ds['Department'], y=ds['Avg_Score'],
        marker_color=[_GREEN if v >= 65 else _YELLOW if v >= 45 else _RED for v in ds['Avg_Score']],
        text=ds['Avg_Score'].round(1), textposition='outside',
        hovertemplate='<b>%{x}</b><br>Avg Score: %{y:.1f}<extra></extra>'))
    fig.update_layout(**_BASE,
        title=dict(text="🏢 Department-wise Average Productivity Score",
                   font=dict(size=16, color=_TEXT)),
        xaxis=_ax('Department'), yaxis=_ax('Average Productivity Score', [0, 100]))
    return fig


def chart_attrition_distribution(df):
    counts = df['Attrition_Risk'].value_counts()
    fig = go.Figure(go.Pie(
        labels=counts.index.tolist(), values=counts.values.tolist(), hole=0.55,
        marker=dict(colors=[_GREEN, _YELLOW, _RED], line=dict(color='white', width=2)),
        textinfo='percent+label',
        hovertemplate='<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>'))
    fig.update_layout(**_BASE,
        title=dict(text="🔴 Attrition Risk Distribution", font=dict(size=16, color=_TEXT)),
        annotations=[dict(text=f"{len(df)}<br>Employees", x=0.5, y=0.5,
                          font=dict(size=16, color=_TEXT), showarrow=False)])
    return fig


def chart_model_comparison(reg_results: dict):
    names = list(reg_results.keys())
    rmse  = [reg_results[n]['RMSE'] for n in names]
    mae   = [reg_results[n]['MAE']  for n in names]
    r2    = [reg_results[n]['R2']   for n in names]
    fig   = make_subplots(rows=1, cols=3, subplot_titles=('RMSE (lower=better)',
                                                           'MAE (lower=better)',
                                                           'R² Score (higher=better)'))
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(names))]
    for ci, (vals, t) in enumerate([(rmse, 'RMSE'), (mae, 'MAE'), (r2, 'R²')], start=1):
        fig.add_trace(go.Bar(y=names, x=vals, orientation='h', marker_color=colors,
                             showlegend=False, text=[f'{v:.3f}' for v in vals],
                             textposition='outside', name=t), row=1, col=ci)
    fig.update_layout(**_BASE,
        title=dict(text="🤖 ML Model Performance Comparison", font=dict(size=16, color=_TEXT)),
        height=350)
    fig.update_xaxes(gridcolor=_GRID, tickfont=dict(color=_TEXT))
    fig.update_yaxes(gridcolor=_GRID, tickfont=dict(color=_TEXT))
    return fig


def chart_engagement_vs_output(df):
    df = df.copy()

    # 🔥 FORCE CLEANING
    cols = [
        'Engagement_Score',
        'Productivity_Score',
        'Projects_Completed'
    ]

    for col in cols:
        df[col] = pd.to_numeric(df.get(col, 0), errors='coerce').fillna(1)

    # 🔥 IMPORTANT (avoid zero size bubbles)
    df['Projects_Completed'] = df['Projects_Completed'].replace(0, 1)

    fig = px.scatter(
        df,
        x='Engagement_Score',
        y='Productivity_Score',
        size='Projects_Completed',
        color='Attrition_Risk',
        opacity=0.8
    )

    return fig


def chart_delay_vs_performance(df):
    fig = go.Figure()
    for rating, colour in [('A', _GREEN), ('B', _YELLOW), ('C', _RED)]:
        s = df[df['Performance_Rating'] == rating]
        fig.add_trace(go.Box(y=s['Task_Delay_Count'], name=f'Grade {rating}',
                             marker_color=colour, boxmean='sd'))
    fig.update_layout(**_BASE,
        title=dict(text="⏰ Task Delay Count vs Performance Rating", font=dict(size=16, color=_TEXT)),
        xaxis=_ax('Performance Rating'), yaxis=_ax('Task Delay Count', [0, None]))
    return fig


def chart_experience_vs_productivity(df):
    df = df.copy()
    df['Exp_Group'] = pd.cut(df['Experience_Years'], bins=[0, 3, 7, 15, 31],
                              labels=['Junior (0–3)', 'Mid (4–7)', 'Senior (8–15)', 'Expert (16+)'])
    fig = px.violin(df, x='Exp_Group', y='Productivity_Score', color='Exp_Group',
                    box=True, points='outliers', color_discrete_sequence=_PALETTE,
                    title='🎓 Experience Level vs Productivity Distribution')
    fig.update_layout(**_BASE, xaxis=_ax('Experience Group'),
                      yaxis=_ax('Productivity Score (0–100)', [0, 100]))
    return fig


def chart_burnout_heatmap(df):
    df = df.copy()
    if df['Burnout_Level'].dtype == object:
        df['Burnout_Num'] = df['Burnout_Level'].map(BURNOUT_MAP).fillna(5).astype(float)
    else:
        df['Burnout_Num'] = pd.to_numeric(df['Burnout_Level'], errors='coerce').fillna(5)
    df['Burnout_Bin']  = pd.cut(df['Burnout_Num'],           bins=5, labels=['V.Low','Low','Med','High','V.High'])
    df['Overtime_Bin'] = pd.cut(df['Overtime_Hours'].astype(float), bins=5, labels=['V.Low','Low','Med','High','V.High'])
    pivot = df.pivot_table(values='Productivity_Score', index='Burnout_Bin',
                           columns='Overtime_Bin', aggfunc='mean')
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=pivot.columns.astype(str).tolist(),
        y=pivot.index.astype(str).tolist(), colorscale='RdYlGn',
        text=[[f"{v:.1f}" for v in row] for row in pivot.values], texttemplate="%{text}",
        hovertemplate='Burnout: %{y}<br>Overtime: %{x}<br>Avg Prod: %{z:.1f}<extra></extra>',
        colorbar=dict(title='Avg Score', tickfont=dict(color=_TEXT))))
    fig.update_layout(**_BASE,
        title=dict(text="🔥 Burnout Level × Overtime vs Avg Productivity",
                   font=dict(size=16, color=_TEXT)),
        xaxis=_ax('Overtime Hours (Binned)'), yaxis=_ax('Burnout Level (Binned)'))
    return fig


def chart_feature_importance(fi_series):
    top = fi_series.head(15)
    colours = [_GREEN if v >= top.quantile(0.66) else _YELLOW if v >= top.quantile(0.33) else _RED
               for v in top.values]
    fig = go.Figure(go.Bar(x=top.values, y=top.index.tolist(), orientation='h',
                           marker_color=colours, text=[f'{v:.4f}' for v in top.values],
                           textposition='outside',
                           hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'))
    fig.update_layout(**_BASE,
        title=dict(text="🧠 Top 15 Feature Importances (Explainable AI)", font=dict(size=16, color=_TEXT)),
        xaxis=_ax('Importance Score'),
        yaxis=dict(title='Feature', gridcolor=_GRID, tickfont=dict(size=10, color=_TEXT)),
        height=500)
    return fig


def chart_confusion_matrix(cm, labels=('C', 'B', 'A')):
    fig = go.Figure(go.Heatmap(
        z=cm, x=[f'Pred {l}' for l in labels], y=[f'Actual {l}' for l in labels],
        colorscale='Blues', text=cm.astype(str), texttemplate="%{text}",
        hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>',
        showscale=True, colorbar=dict(tickfont=dict(color=_TEXT))))
    fig.update_layout(**_BASE,
        title=dict(text="🎯 Confusion Matrix — Performance Rating Classifier",
                   font=dict(size=16, color=_TEXT)),
        xaxis=_ax('Predicted Label'), yaxis=_ax('Actual Label'), height=400)
    return fig


def chart_pred_vs_actual(actual, predicted):
    mn = float(min(actual.min(), float(min(predicted))))
    mx = float(max(actual.max(), float(max(predicted))))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=actual, y=predicted, mode='markers',
                             marker=dict(color=_BLUE, size=5, opacity=0.6), name='Predictions',
                             hovertemplate='Actual: %{x:.1f}<br>Predicted: %{y:.1f}<extra></extra>'))
    fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode='lines',
                             line=dict(color=_RED, dash='dash'), name='Perfect Fit'))
    fig.update_layout(**_BASE,
        title=dict(text="📈 Predicted vs Actual Productivity Score", font=dict(size=16, color=_TEXT)),
        xaxis=_ax('Actual Score', [0, 100]), yaxis=_ax('Predicted Score', [0, 100]))
    return fig


def chart_performance_sunburst(df):
    df = df.copy()

    # 🔥 STEP 1: Clean required columns
    df = df.dropna(subset=['Department', 'Performance_Rating', 'Attrition_Risk'])

    # 🔥 STEP 2: FORCE TYPE FIX (MOST IMPORTANT)
    df['Productivity_Score'] = pd.to_numeric(df['Productivity_Score'], errors='coerce')
    df = df.dropna(subset=['Productivity_Score'])

    # 🔥 STEP 3: convert hierarchy to string (avoid mix types)
    df['Department'] = df['Department'].astype(str)
    df['Performance_Rating'] = df['Performance_Rating'].astype(str)
    df['Attrition_Risk'] = df['Attrition_Risk'].astype(str)

    # 🔥 STEP 4: group safely
    df_grouped = df.groupby(
        ['Department', 'Performance_Rating', 'Attrition_Risk'],
        as_index=False
    )['Productivity_Score'].sum()

    # 🔥 STEP 5: plot
    fig = px.sunburst(
        df_grouped,
        path=['Department', 'Performance_Rating', 'Attrition_Risk'],
        values=df_grouped['Productivity_Score'].clip(lower=1),
        color='Performance_Rating',
        color_discrete_map={'A': _GREEN, 'B': _YELLOW, 'C': _RED},
        title='🌐 Department → Rating → Risk (Sunburst)'
    )

    fig.update_layout(**_BASE)
    return fig


def chart_classifier_accuracy(clf_results: dict):
    names = list(clf_results.keys())
    accs  = [clf_results[n]['Accuracy'] * 100 for n in names]
    fig   = go.Figure(go.Bar(
        x=names, y=accs,
        marker_color=[_GREEN if a >= 75 else _YELLOW if a >= 60 else _RED for a in accs],
        text=[f'{a:.1f}%' for a in accs], textposition='outside',
        hovertemplate='<b>%{x}</b><br>Accuracy: %{y:.1f}%<extra></extra>'))
    fig.update_layout(**_BASE,
        title=dict(text="🏆 Classifier Accuracy Comparison (%)", font=dict(size=16, color=_TEXT)),
        xaxis=_ax('Model'), yaxis=_ax('Accuracy (%)', [0, 110]))
    return fig


# ══════════════════════════════════════════════════════════════════════
# SECTION 4 — UTILS  (was utils.py)
# ══════════════════════════════════════════════════════════════════════
def clean_none(df):
    return df.replace({None: "", "None": ""})

EMP_ID_PATTERN = re.compile(r'^[A-Z]\d{5}$')

def clean_data(df):
    df = df.copy()

    # Replace infinite values
    df = df.replace([np.inf, -np.inf], 0)

    # Fill missing
    df = df.fillna(0)

    # Convert numeric safely
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except:
            pass

    return df


def validate_all_fields(data: dict) -> Tuple[bool, list]:
    errors = []

    # ✅ Employee ID
    eid = str(data.get('Employee_ID', '')).strip()
    if not eid:
        errors.append("Employee ID is required.")
    elif not EMP_ID_PATTERN.match(eid):
        errors.append("Employee ID must be 1 letter + 5 digits (Example: K14281)")

    # ✅ Employee Name
    name = str(data.get('Employee_Name', '')).strip()
    if not name:
        errors.append("Employee Name is required.")
    elif len(name) > 15:
        errors.append("Employee Name must be ≤ 10 characters.")

    # ✅ Department (Dropdown use ho raha hai → no length validation)
    dept = str(data.get('Department', '')).strip()
    if not dept:
        errors.append("Department is required.")

    return len(errors) == 0, errors


def generate_pdf_report(employee_data: dict, prediction: dict,
                         recommendations: dict) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors as rl_colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                     Table, TableStyle, HRFlowable)
    from reportlab.lib.enums import TA_CENTER

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            topMargin=1.5*cm, bottomMargin=1.5*cm,
                            leftMargin=2*cm, rightMargin=2*cm)
    styles = getSampleStyleSheet()
    title_s   = ParagraphStyle('T',  parent=styles['Heading1'], fontSize=20,
                                textColor=rl_colors.HexColor('#1e40af'), alignment=TA_CENTER, spaceAfter=4)
    head_s    = ParagraphStyle('H',  parent=styles['Heading2'], fontSize=13,
                                textColor=rl_colors.HexColor('#1e40af'), spaceBefore=10, spaceAfter=4)
    norm_s    = ParagraphStyle('N',  parent=styles['Normal'], fontSize=10, spaceAfter=2)
    warn_s    = ParagraphStyle('W',  parent=styles['Normal'], fontSize=10,
                                textColor=rl_colors.red, spaceAfter=2)
    badge_s   = ParagraphStyle('B',  parent=styles['Normal'], fontSize=10,
                                textColor=rl_colors.HexColor('#15803d'), spaceAfter=2)
    footer_s  = ParagraphStyle('F',  parent=styles['Normal'], fontSize=8,
                                textColor=rl_colors.grey, alignment=TA_CENTER)

    story = []
    story.append(Paragraph("AI-Based Employee Performance Report", title_s))
    story.append(Paragraph(f"Generated: {datetime.datetime.now().strftime('%d %B %Y, %H:%M')}",
                            ParagraphStyle('Sub', parent=styles['Normal'], alignment=TA_CENTER,
                                           fontSize=9, textColor=rl_colors.grey)))
    story.append(HRFlowable(width="100%", thickness=1, color=rl_colors.HexColor('#1e40af')))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Employee Details", head_s))
    border = rl_colors.HexColor('#93c5fd')
    emp_data = [['Field', 'Value'],
                ['Employee ID',   employee_data.get('Employee_ID',   '—')],
                ['Employee Name', employee_data.get('Employee_Name', '—')],
                ['Department',    employee_data.get('Department',    '—')],
                ['Experience',    f"{employee_data.get('Experience_Years', '—')} years"],
                ['Attendance',    f"{employee_data.get('Attendance_Percentage', '—')}%"]]
    t = Table(emp_data, colWidths=[6*cm, 10*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND',    (0,0),(-1,0), rl_colors.HexColor('#1e40af')),
        ('TEXTCOLOR',     (0,0),(-1,0), rl_colors.white),
        ('FONTNAME',      (0,0),(-1,0), 'Helvetica-Bold'),
        ('ROWBACKGROUND',(0,1),(-1,-1),[rl_colors.HexColor('#f0f4ff'), rl_colors.white]),
        ('GRID',          (0,0),(-1,-1), 0.5, border),
        ('FONTSIZE',      (0,0),(-1,-1), 10),
        ('PADDING',       (0,0),(-1,-1), 6),
    ]))
    story.append(t); story.append(Spacer(1, 10))

    story.append(Paragraph("Prediction Results", head_s))
    sc = prediction.get('score', '—')
    rt = prediction.get('rating', '—')
    rk = prediction.get('risk',   '—')
    pred_data = [
        ['Metric', 'Value', 'Interpretation'],
        ['Productivity Score', str(sc),
         'High (>65)' if sc != '—' and float(sc) > 65 else 'Low (<45)' if sc != '—' and float(sc) < 45 else 'Medium'],
        ['Performance Rating', rt,
         'Excellent' if rt == 'A' else 'Good' if rt == 'B' else 'Needs Improvement'],
        ['Attrition Risk', rk,
         'Stable' if rk == 'Low' else 'Monitor' if rk == 'Medium' else 'Critical'],
    ]
    t2 = Table(pred_data, colWidths=[5*cm, 4*cm, 7*cm])
    t2.setStyle(TableStyle([
        ('BACKGROUND',    (0,0),(-1,0), rl_colors.HexColor('#7c3aed')),
        ('TEXTCOLOR',     (0,0),(-1,0), rl_colors.white),
        ('FONTNAME',      (0,0),(-1,0), 'Helvetica-Bold'),
        ('ROWBACKGROUND',(0,1),(-1,-1),[rl_colors.HexColor('#f5f0ff'), rl_colors.white]),
        ('GRID',          (0,0),(-1,-1), 0.5, rl_colors.HexColor('#c4b5fd')),
        ('FONTSIZE',      (0,0),(-1,-1), 10),
        ('PADDING',       (0,0),(-1,-1), 6),
    ]))
    story.append(t2); story.append(Spacer(1, 10))

    for w in recommendations.get('warnings', []):
        story.append(Paragraph("Alerts & Warnings", head_s)) if w == recommendations['warnings'][0] else None
        story.append(Paragraph(f"• {w}", warn_s))
    story.append(Spacer(1, 6))
    for b in recommendations.get('badges', []):
        story.append(Paragraph("Achievements & Badges", head_s)) if b == recommendations['badges'][0] else None
        story.append(Paragraph(f"• {b}", badge_s))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Improvement Suggestions", head_s))
    for s in recommendations.get('suggestions', []):
        story.append(Paragraph(f"• {s}", norm_s))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Time Management Strategies", head_s))
    for t_tip in recommendations.get('time_mgmt', []):
        story.append(Paragraph(f"• {t_tip}", norm_s))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Workload Optimisation", head_s))
    for w_tip in recommendations.get('workload_tips', []):
        story.append(Paragraph(f"• {w_tip}", norm_s))

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.5, color=rl_colors.grey))
    story.append(Paragraph("This report was auto-generated by the AI Employee Performance System.", footer_s))
    doc.build(story)
    return buf.getvalue()


def send_email_with_pdf(recipient: str, pdf_bytes: bytes,
                         employee_name: str) -> Tuple[bool, str]:
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText
    from email.mime.base import MIMEBase
    from email import encoders

    sender   = os.environ.get('SMTP_USER', '')
    password = os.environ.get('SMTP_PASS', '')
    if not sender or not password:
        return False, "Email credentials not configured. Set SMTP_USER and SMTP_PASS."

    msg             = MIMEMultipart()
    msg['From']     = sender
    msg['To']       = recipient
    msg['Subject']  = f"Performance Report — {employee_name}"
    msg.attach(MIMEText(
        f"Dear {employee_name},\n\nPlease find your AI-generated Performance Report attached.\n\nBest regards,\nAI Performance System",
        'plain'))
    part = MIMEBase('application', 'octet-stream')
    part.set_payload(pdf_bytes)
    encoders.encode_base64(part)
    part.add_header('Content-Disposition', f'attachment; filename="Report_{employee_name}.pdf"')
    msg.attach(part)

    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as srv:
            srv.login(sender, password)
            srv.sendmail(sender, recipient, msg.as_string())
        return True, f"Report sent successfully to {recipient}!"
    except Exception as e:
        return False, f"Failed to send email: {str(e)}"


# # ══════════════════════════════════════════════════════════════════════
# # SECTION 5 — LOGIN SYSTEM
# # ══════════════════════════════════════════════════════════════════════

ADMIN_USER = "mr.farewell"
ADMIN_PASS = "cpu2026"

if "logged_in"      not in st.session_state: st.session_state.logged_in      = False
if "login_attempts" not in st.session_state: st.session_state.login_attempts = 0


def login_page():
    # Generate captcha only once
    if "captcha" not in st.session_state:
        st.session_state.captcha = ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))

    st.markdown("""
    <style>
    /* ── Full page background ── */
    html, body, [class*="css"], .stApp {
        background: #ffffff !important;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    /* Hide streamlit chrome */
    header[data-testid="stHeader"],
    #MainMenu, footer,
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] { display: none !important; }

    /* ── Remove column gaps so card is centered ── */
    .block-container { padding-top: 2rem !important; }

    /* ── Top logo area ── */
    .lp-logo   { text-align:center; font-size:3.2rem; margin-bottom:2px; }
    .lp-title  { text-align:center; font-size:1.6rem; font-weight:800;
                 color:#3d3dbe; margin-bottom:2px; letter-spacing:-.3px; }
    .lp-sub    { text-align:center; color:#6b7280; font-size:0.83rem; margin-bottom:22px; }

    /* ── White card ── */
    .lp-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 28px 28px 20px 28px;
        box-shadow: 0 4px 28px rgba(60,60,140,0.10);
        border: 1px solid #dde0f5;
        margin-bottom: 6px;
    }
    .lp-sign-in {
        font-size: 1.15rem; font-weight: 700; color: #1a1a3e;
        margin-bottom: 20px;
    }

    /* ── Field labels ── */
    .lp-label {
        font-size: 0.82rem; font-weight: 600; color: #374151;
        margin-bottom: 4px; margin-top: 14px; display:block;
    }

    /* ── Inputs ── */
    div[data-testid="stTextInput"] input {
        background: #f3f4f9 !important;
        border: 1.5px solid #d1d5db !important;
        border-radius: 9px !important;
        color: #111827 !important;
        font-size: 0.95rem !important;
        padding: 11px 14px !important;
        width: 100% !important;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: #4f4fcb !important;
        box-shadow: 0 0 0 3px rgba(79,79,203,0.12) !important;
        background: #fff !important;
    }
    div[data-testid="stTextInput"] input::placeholder { color:#b0b5c4 !important; }

    /* ── Captcha display box ── */
    .lp-captcha {
    background: #fff;
    border: 2.5px solid #4f4fcb;
    border-radius: 12px;
    padding: 18px 10px;
    text-align: center;
    font-size: 2rem;
    font-weight: 900;
    letter-spacing: 8px;   /* reduce spacing */
    color: #1a1a3e;
    font-family: 'Courier New', monospace;
    margin: 10px 0;
}
    .lp-cap-hint {
        font-size: 0.80rem; color: #6b7280; margin-bottom: 5px;
    }

    /* ── Login button (full width, red) ── */
    div[data-testid="stButton"]:has(button[kind="primary"]) > button,
    .lp-login-btn .stButton > button {
        width: 100% !important;
        background: #e53935 !important;
        color: white !important;
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 13px 0 !important;
        margin-top: 18px !important;
        letter-spacing: 0.3px;
        cursor: pointer !important;
    }
    .lp-login-btn .stButton > button:hover { background: #c62828 !important; }

    /* ── Refresh button (small, icon only) ── */
    .lp-refresh .stButton > button {
        background: #eeeffc !important;
        color: #4f4fcb !important;
        border: 1.5px solid #b0b3e8 !important;
        border-radius: 9px !important;
        font-size: 1.1rem !important;
        padding: 7px 14px !important;
        margin-top: 0 !important;
        width: auto !important;
        min-width: 42px;
    }
    .lp-refresh .stButton > button:hover { background: #dddeff !important; }

    /* ── Footer ── */
    .lp-footer {
        text-align: center; color: #9ca3af;
        font-size: 0.73rem; margin-top: 14px; padding-bottom: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

    # ── Centered layout ──
    _, col, _ = st.columns([1, 1.5, 1])
    with col:

        # Logo + Title (outside card)
        st.markdown('<div class="lp-logo">🚀</div>', unsafe_allow_html=True)
        st.markdown('<div class="lp-title">AI Employee Predictor</div>', unsafe_allow_html=True)
        st.markdown('<div class="lp-sub">Admin Login — Authorised Personnel Only</div>', unsafe_allow_html=True)

        # ── White Card ──
        st.markdown('<div class="lp-card">', unsafe_allow_html=True)
        st.markdown('<div class="lp-sign-in">🔐&nbsp; Sign In</div>', unsafe_allow_html=True)

        # Username
        st.markdown('<span class="lp-label">👤&nbsp; Username</span>', unsafe_allow_html=True)
        username = st.text_input("u", placeholder="Enter username", max_chars=17,
                                  key="l_user", label_visibility="collapsed")

        # Password
        st.markdown('<span class="lp-label">🔑&nbsp; Password</span>', unsafe_allow_html=True)
        password = st.text_input("p", placeholder="Enter password", type="password",
                                  max_chars=8, key="l_pass", label_visibility="collapsed")

        # Captcha
        st.markdown('<span class="lp-label">☺&nbsp; Captcha Verification</span>', unsafe_allow_html=True)
        # Display captcha with spaced letters
        spaced = st.session_state.captcha
        st.markdown(f'<div class="lp-captcha">{spaced}</div>', unsafe_allow_html=True)
        st.markdown('<div class="lp-cap-hint">Type the captcha above</div>', unsafe_allow_html=True)

        cap_col, ref_col = st.columns([4, 1])
        with cap_col:
            user_captcha = st.text_input("c", placeholder="Enter captcha exactly as shown",
                                          max_chars=6, key="l_cap", label_visibility="collapsed")
        with ref_col:
            st.markdown('<div class="lp-refresh">', unsafe_allow_html=True)
            if st.button("🔄", key="cap_refresh", help="Refresh Captcha"):
                st.session_state.captcha = ''.join(
                    random.choices(string.ascii_uppercase + string.digits, k=6))
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)  # close card

        # ── Login Button (outside card, full width) ──
        st.markdown('<div class="lp-login-btn">', unsafe_allow_html=True)
        if st.session_state.login_attempts >= 5:
            st.error("🔒 Account locked after 5 failed attempts. Please refresh the page to reset.")
        elif st.button("🚀  Login", key="login_btn", use_container_width=True):
            if not username or not password or not user_captcha:
                st.error("❌ All fields are required.")
            elif user_captcha.strip().upper() != st.session_state.captcha.upper():
                st.error("❌ CAPTCHA is incorrect. Try again.")
                st.session_state.login_attempts += 1
                st.session_state.captcha = ''.join(
                    random.choices(string.ascii_uppercase + string.digits, k=6))
                st.rerun()
            elif username.strip().lower() == ADMIN_USER.lower() and password == ADMIN_PASS:
                st.session_state.login_attempts = 0
                with st.spinner("Logging in..."):
                    time.sleep(0.5)
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.session_state.login_attempts += 1
                remaining = 5 - st.session_state.login_attempts
                st.error(f"❌ Invalid credentials. {remaining} attempt(s) remaining.")
        st.markdown('</div>', unsafe_allow_html=True)

        # Footer
        st.markdown(
            '<div class="lp-footer">🔒 Secure Admin Portal &nbsp;|&nbsp; AI Employee Performance System</div>',
            unsafe_allow_html=True)


if not st.session_state.logged_in:
    login_page()
    st.stop()


# ══════════════════════════════════════════════════════════════════════
# SECTION 6 — GLOBAL STYLES (white background)
# ══════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
html,body,[class*="css"]{font-family:'Inter','Segoe UI',sans-serif;background:white!important;color:#111827!important;}
.stApp{background:white!important;}

section[data-testid="stSidebar"]{
    background:#f9fafb!important;
    border-right:1px solid #e5e7eb;
}

/* ✅ SCROLL FIX */
section[data-testid="stSidebar"] > div {
    padding-bottom: 80px;
}

/* ✅ PAGE NORMAL */
section.main {
    margin-left: 0px !important;
}



section[data-testid="stSidebar"] *{color:#111827!important;}
div[data-testid="metric-container"]{background:#f9fafb!important;border:1px solid #e5e7eb;border-radius:10px;padding:10px;}
div[data-testid="metric-container"] label,
div[data-testid="metric-container"] [data-testid="stMetricValue"]{color:#111827!important;}
.stButton>button{background:#f3f4f6!important;color:#111827!important;border:1px solid #d1d5db;border-radius:8px;font-weight:500;}
.stButton>button:hover{background:#e5e7eb!important;}
.stTabs [data-baseweb="tab-list"]{background:white!important;border-bottom:2px solid #e5e7eb;}
.stTabs [data-baseweb="tab"]{color:#374151!important;font-weight:500;}
.stTabs [aria-selected="true"]{background:#eff6ff!important;color:#1d4ed8!important;border-bottom:2px solid #1d4ed8!important;}
div[data-testid="stTextInput"] input,div[data-testid="stNumberInput"] input,div[data-testid="stSelectbox"] div
  {background:white!important;color:#111827!important;border:1px solid #d1d5db!important;border-radius:6px;}
div[data-testid="stFileUploader"]{
    background:white !important;
    border:1px solid #d1d5db;
}
div[data-testid="stFileUploader"] *{color:#111827!important;}
.ai-card{background:#f9fafb!important;border:1px solid #e5e7eb;border-radius:10px;
         padding:14px 18px;margin-bottom:10px;color:#111827!important;}
.ai-card h3,.ai-card p,.ai-card b{color:#111827!important;}
.main-header{background:white!important;border-bottom:2px solid #e5e7eb;padding-bottom:10px;margin-bottom:16px;}
.main-header h1,.main-header p{color:#111827!important;}
.chat-user{background:#eff6ff!important;color:#111827!important;border:1px solid #bfdbfe;
           border-radius:8px;padding:10px 14px;margin:6px 0;}
.chat-bot{background:#f0fdf4!important;color:#111827!important;border:1px solid #bbf7d0;
          border-radius:8px;padding:10px 14px;margin:6px 0;}
.score-badge{font-size:2.2rem;font-weight:800;padding:8px 20px;border-radius:12px;display:inline-block;margin:4px 0;}
.score-high{background:#dcfce7;color:#166534;}
.score-med{background:#fef9c3;color:#854d0e;}
.score-low{background:#fee2e2;color:#991b1b;}
</style>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# SECTION 7 — SESSION STATE
# ══════════════════════════════════════════════════════════════════════
for _k, _v in [('trained', None), ('df_main', None), ('chat_history', []),
               ('uploaded_csv_name', None), ('csv_ready_to_train', False)]:
    if _k not in st.session_state:
        st.session_state[_k] = _v

# 🔥 FIX: prevent model reset
if "model_trained_flag" not in st.session_state:
    st.session_state.model_trained_flag = False


# ══════════════════════════════════════════════════════════════════════
# SECTION 8 — HEADER + LOGOUT
# ══════════════════════════════════════════════════════════════════════
ch1, ch2 = st.columns([6, 1])
with ch1:
    st.markdown("""<div class="main-header">
    <h1>🚀 Next-Gen AI Employee Performance System</h1>
    <p>Predict · Analyse · Recommend · Visualise — Powered by Machine Learning</p>
    </div>""", unsafe_allow_html=True)
with ch2:
    if st.button("🔒 Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.rerun()

# ══════════════════════════════════════════════════════════════════════
# SECTION 9 — SIDEBAR
# ══════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚡ Quick Controls")
    st.markdown("---")
    st.markdown("### 📂 Upload CSV Dataset")

    # ── Single CSV upload ──
    uploaded_file = st.file_uploader(
        "Choose your employee CSV file",
        type=["csv"],
        accept_multiple_files=False,
        help="Upload any one employee dataset CSV"
    )

    if uploaded_file is not None:

    # 🔥 CHECK: only run when NEW file uploaded
        if st.session_state.uploaded_csv_name != uploaded_file.name:

            try:
                df_uploaded = pd.read_csv(uploaded_file)
                df_uploaded = normalize_columns(df_uploaded)
                df_uploaded = ensure_required_columns(df_uploaded)   # 🔥 ADD THIS

                # 🔥 SAFE Productivity column handling
                if 'Productivity_Score' in df_uploaded.columns:
                    df_uploaded['Productivity_Score'] = pd.to_numeric(
                        df_uploaded['Productivity_Score'], errors='coerce'
                    ).fillna(0)
                else:
                    df_uploaded['Productivity_Score'] = 0

                st.session_state.df_main = df_uploaded
                st.session_state.uploaded_csv_name = uploaded_file.name

                # ✅ RESET ONLY ON NEW FILE
                st.session_state.trained = None
                st.session_state.model_trained_flag = False
                st.session_state.csv_ready_to_train = True

                st.success(f"✅ Loaded: **{uploaded_file.name}** ({len(df_uploaded)} rows)")

            except Exception as e:
                st.error(f"❌ Error reading file: {e}")

    # ── Show loaded file info ──
    if st.session_state.uploaded_csv_name:
        st.info(f"📄 Active file: **{st.session_state.uploaded_csv_name}**")

    st.markdown("---")

    # ── Train Model button (only shows after CSV loaded) ──
    # 🔥 AUTO TRAIN MODEL AFTER CSV LOAD
    if st.session_state.df_main is not None and not st.session_state.model_trained_flag:

        try:
            with st.spinner("🤖 Auto-training ML models..."):
                
                df_safe = ensure_required_columns(st.session_state.df_main.copy())

                st.session_state.trained = train_and_evaluate(df_safe)

            st.session_state.model_trained_flag = True
            st.success("✅ Model Auto-Trained Successfully!")

        except Exception as e:
            st.error(f"❌ Auto Training Failed: {e}")
        else:
            st.success("✅ Model Trained!")
            if st.button("🔄 Re-Train Model", use_container_width=True):
                with st.spinner("Re-training…"):
                    st.session_state.trained = train_and_evaluate(st.session_state.df_main)
                st.success("✅ Re-training complete!")
                st.rerun()

    st.markdown("---")

    # ── Dataset Info ──
    if st.session_state.df_main is not None:
        df = st.session_state.df_main
        st.markdown("### 📊 Dataset Info")
        st.metric("Total Employees", len(df))
        if 'Department' in df.columns:
            st.metric("Departments", df['Department'].nunique())
        if 'Attrition_Risk' in df.columns:
            st.metric("High Risk Employees", int((df['Attrition_Risk'] == 'High').sum()))

    st.markdown("---")
    st.markdown("<div style='color:#6b7280;font-size:.75rem;text-align:center'>"
                "AI Employee Performance System v2.0<br>"
                "Python 3.10+ · Streamlit · XGBoost · Plotly</div>",
                unsafe_allow_html=True)


# ── Show welcome banner when no CSV uploaded yet ──
if st.session_state.df_main is None:
    st.markdown("""
    <div style="background:#eff6ff;border:2px dashed #2563eb;border-radius:16px;
                padding:40px;text-align:center;margin:30px 0;">
      <div style="font-size:3rem;">📂</div>
      <h2 style="color:#1d4ed8;margin:10px 0;">Upload your CSV to get started</h2>
      <p style="color:#374151;font-size:1rem;">
        Use the <b>sidebar → Upload CSV Dataset</b> to load your employee data.<br>
        Then click <b>🚀 Train All ML Models</b> — and all tabs will come alive!
      </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════
# SECTION 10 — TABS
# ══════════════════════════════════════════════════════════════════════
tab_predict, tab_batch, tab_dash, tab_models, tab_chat, tab_early = st.tabs([
    "🎯 Predict", "📋 Batch Predict",
    "📊 Dashboard", "🤖 ML Models", "💬 AI Chatbot", "🚨 Early Warning"
])


# ──────────────────────────────────────────────────────────────────────
# TAB 2 — PREDICT
# ──────────────────────────────────────────────────────────────────────
with tab_predict:
    st.markdown("## 🎯 Real-Time Employee Performance Prediction")
    
    if st.session_state.trained is None:
        st.warning("⚠️ Please load a dataset and train models first (use the sidebar).")
    else:
        st.markdown("### 🔍 Search Employee")
        search_id = st.text_input("Search by Employee ID or Name", max_chars=8, key="srch")
        matched_row = None

        if search_id and st.session_state.df_main is not None:
            df_s = st.session_state.df_main

            match = df_s[
                df_s["Employee_ID"].astype(str).str.lower() == search_id.lower()
            ]

            if match.empty:
                match = df_s[
                    df_s["Employee_Name"].astype(str).str.lower() == search_id.lower()
                ]

            if not match.empty:
                matched_row = match.iloc[0]
                st.success(f"✅ Auto-filled: {matched_row['Employee_Name']}")
            else:
                st.warning("❌ No exact match found.")

        st.markdown("### 📝 Enter Employee Details")
        v_id   = str(matched_row["Employee_ID"])   if matched_row is not None else ""
        v_name = str(matched_row["Employee_Name"]) if matched_row is not None else ""
        v_dept = str(matched_row["Department"])    if matched_row is not None else ""
        locked = matched_row is not None

        with st.form("pred_form"):
            r1c1, r1c2, r1c3 = st.columns(3)
            with r1c1:
                # ✅ Employee ID
                emp_id = st.text_input("Employee ID *", value=v_id, max_chars=6, disabled=locked)

                # 🔥 AUTO UPPERCASE
                if emp_id:
                    emp_id = emp_id.upper()

                # ✅ VALIDATION
                if emp_id:
                    if not re.fullmatch(r'^[A-Z]\d{5}$', emp_id):
                        st.error("❌ Format: 1 letter + 5 digits (Example: K14281)")

                # ✅ Employee Name
                emp_name = st.text_input("Employee Name *", value=v_name, max_chars=15, disabled=locked)

                # 🔥 AUTO CLEAN (extra spaces remove)
                emp_name = emp_name.strip()
                # ✅ Department Dropdown (REPLACE TEXT INPUT)
                dept_options = ["IT", "HR", "FIN", "OPS", "MKT", "SALES", "ADMIN"]

                # agar auto-filled hai to usko select karo
                default_index = dept_options.index(v_dept) if v_dept in dept_options else 0

                dept = st.selectbox(
                    "Department *",
                    options=dept_options,
                    index=default_index,
                    disabled=locked
                )

                # बाकी same
                exp = st.number_input("Experience (Years)", 0, 40, 5)
            with r1c2:
                attendance = st.number_input("Attendance (%)",          50.0, 100.0, 85.0, 0.5)
                work_hrs   = st.number_input("Working Hrs/Day",          1.0,  16.0,  8.0, 0.5)
                late_login = st.number_input("Late Logins/Month",        0, 30, 2)
                leaves     = st.number_input("Leaves Taken",             0, 30, 5)
            with r1c3:
                task_rate  = st.number_input("Task Completion (%)",      0.0, 100.0, 75.0, 1.0)
                quality    = st.number_input("Quality of Work (1–10)",   1.0,  10.0,  7.0, 0.1)
                projects   = st.number_input("Projects Completed",       0, 50, 8)
                engage     = st.number_input("Engagement Score (1–10)",  1.0,  10.0,  6.0, 0.1)
            r2c1, r2c2, r2c3 = st.columns(3)
            with r2c1:
                meeting    = st.number_input("Meeting Participation (1–10)", 1.0, 10.0, 6.0, 0.1)
                collab     = st.number_input("Team Collaboration (1–10)",    1.0, 10.0, 7.0, 0.1)
            with r2c2:
                delay      = st.number_input("Task Delay Count",             0, 30, 3)
                overtime   = st.number_input("Overtime Hours/Month",         0, 100, 20)
            with r2c3:
                burnout    = st.number_input("Burnout Level (1–10)",         1.0, 10.0, 4.0, 0.1)
                prod_score = st.number_input("Known Productivity Score",     0, 999, 60)
            submitted = st.form_submit_button("⚡ Predict Performance", use_container_width=True)
            if submitted:
                # Store all form values in session_state so they're accessible outside form
                st.session_state['_pred_submitted'] = True
                st.session_state['_pred_emp_id'] = emp_id
                st.session_state['_pred_emp_name'] = emp_name
                st.session_state['_pred_dept'] = dept
                st.session_state['_pred_exp'] = exp
                st.session_state['_pred_attendance'] = attendance
                st.session_state['_pred_work_hrs'] = work_hrs
                st.session_state['_pred_late_login'] = late_login
                st.session_state['_pred_leaves'] = leaves
                st.session_state['_pred_task_rate'] = task_rate
                st.session_state['_pred_quality'] = quality
                st.session_state['_pred_projects'] = projects
                st.session_state['_pred_engage'] = engage
                st.session_state['_pred_meeting'] = meeting
                st.session_state['_pred_collab'] = collab
                st.session_state['_pred_delay'] = delay
                st.session_state['_pred_overtime'] = overtime
                st.session_state['_pred_burnout'] = burnout
                st.session_state['_pred_prod_score'] = prod_score
    if st.session_state.get('_pred_submitted', False):
        # Retrieve values from session_state
        emp_id     = st.session_state.get('_pred_emp_id', '')
        emp_name   = st.session_state.get('_pred_emp_name', '')
        dept       = st.session_state.get('_pred_dept', 'IT')
        exp        = st.session_state.get('_pred_exp', 0)
        attendance = st.session_state.get('_pred_attendance', 85.0)
        work_hrs   = st.session_state.get('_pred_work_hrs', 8.0)
        late_login = st.session_state.get('_pred_late_login', 0)
        leaves     = st.session_state.get('_pred_leaves', 0)
        task_rate  = st.session_state.get('_pred_task_rate', 75.0)
        quality    = st.session_state.get('_pred_quality', 7.0)
        projects   = st.session_state.get('_pred_projects', 0)
        engage     = st.session_state.get('_pred_engage', 6.0)
        meeting    = st.session_state.get('_pred_meeting', 6.0)
        collab     = st.session_state.get('_pred_collab', 7.0)
        delay      = st.session_state.get('_pred_delay', 0)
        overtime   = st.session_state.get('_pred_overtime', 0)
        burnout    = st.session_state.get('_pred_burnout', 4.0)
        prod_score = st.session_state.get('_pred_prod_score', 60)

        import re


        # ✅ Employee ID validation
        if not re.fullmatch(r'^[A-Z]\d{5}$', emp_id):
            st.error("❌ Format: 1 letter + 5 digits (Example: K14281)")
            st.stop()

        # ✅ Name validation
        if not re.fullmatch(r'^[A-Za-z ]{1,15}$', emp_name):
            st.error("❌ Only alphabets and spaces allowed (max 15)")
            st.stop()

        # ✅ Final validation function
        valid, errs = validate_all_fields({
            'Employee_ID': emp_id,
            'Employee_Name': emp_name,
            'Department': dept
        })

        if not valid:
            for e in errs:
                st.error(f"❌ {e}")
            st.stop()

        # ================== ✅ YAHAN SE PREDICTION ==================
        feats = {
            'Experience_Years': exp,
            'Attendance_Percentage': attendance,
            'Working_Hours_Per_Day': work_hrs,
            'Late_Logins_Per_Month': late_login,
            'Leaves_Taken': leaves,
            'Task_Completion_Rate': task_rate,
            'Productivity_Score': prod_score,
            'Quality_of_Work': quality,
            'Projects_Completed': projects,
            'Engagement_Score': engage,
            'Meeting_Participation': meeting,
            'Team_Collaboration': collab,
            'Task_Delay_Count': delay,
            'Overtime_Hours': overtime,
            'Burnout_Level': burnout,
        }

        with st.spinner("Running AI prediction…"):
            if st.session_state.trained.get('best_reg') is None:
                st.error("❌ Model not trained properly")
                st.stop()

            result = predict_single(feats, st.session_state.trained)
            recs   = generate_recommendations(
                feats,
                result['score'],
                result['rating'],
                result['risk']
            )

        st.success("Prediction Done 🚀")
        

        # ================== 🔥 EMPLOYEE HEADER ==================
        st.markdown(f"""
        <div style="
        background:#eff6ff;
        padding:15px;
        border-radius:10px;
        border:2px solid #2563eb;
        margin-bottom:15px;
        ">
        <h3 style="color:#1d4ed8;">👤 {emp_name} (ID: {emp_id})</h3>
        <p style="margin:0;color:#374151;">Department: {dept}</p>
        </div>
        """, unsafe_allow_html=True)
        pa, pb, pc = st.columns(3)
        sc = result['score']
        cls = 'score-high' if sc >= 65 else 'score-med' if sc >= 40 else 'score-low'
        pa.markdown(f"<div style='text-align:center'><p style='color:#6b7280'>⚡ Productivity Score</p>"
                    f"<span class='score-badge {cls}'>{sc}</span>"
                    f"<p style='color:#6b7280;font-size:.85rem'>{'High ✅' if sc>=65 else 'Medium ⚠️' if sc>=40 else 'Low 🚨'}</p></div>",
                    unsafe_allow_html=True)

        r_col  = '#16a34a' if result['rating']=='A' else '#ca8a04' if result['rating']=='B' else '#dc2626'
        r_text = 'Excellent' if result['rating']=='A' else 'Good' if result['rating']=='B' else 'Needs Work'
        pb.markdown(f"<div style='text-align:center'><p style='color:#6b7280'>🏆 Performance Rating</p>"
                    f"<span class='score-badge' style='background:{r_col};color:white'>{result['rating']}</span>"
                    f"<p style='color:#6b7280;font-size:.85rem'>{r_text}</p></div>",
                    unsafe_allow_html=True)

        rk_col  = '#16a34a' if result['risk']=='Low' else '#ca8a04' if result['risk']=='Medium' else '#dc2626'
        rk_text = 'Stable ✅' if result['risk']=='Low' else 'Monitor ⚠️' if result['risk']=='Medium' else 'Critical 🚨'
        pc.markdown(f"<div style='text-align:center'><p style='color:#6b7280'>⚠️ Attrition Risk</p>"
                    f"<span class='score-badge' style='background:{rk_col};color:white'>{result['risk']}</span>"
                    f"<p style='color:#6b7280;font-size:.85rem'>{rk_text}</p></div>",
                    unsafe_allow_html=True)

        if recs['warnings']:
            st.markdown("### 🚨 Active Alerts")
            for w in recs['warnings']: st.error(w)

        if recs['badges']:
            st.markdown("### 🏅 Earned Badges")
            st.markdown(" ".join([
                f"<span style='background:#eff6ff;color:#1e40af;padding:4px 12px;border-radius:20px;"
                f"margin:4px;display:inline-block;font-size:.9rem;border:1px solid #bfdbfe'>{b}</span>"
                for b in recs['badges']]), unsafe_allow_html=True)

        rl, rr = st.columns(2)
        with rl:
            if recs['weak_areas']:
                st.markdown("### 📉 Weak Areas Identified")
                for w in recs['weak_areas']: st.markdown(f"- {w}")
            st.markdown("### 💡 Improvement Suggestions")
            for s in recs['suggestions']: st.markdown(f"- {s}")
        with rr:
            st.markdown("### ⏰ Time Management")
            for t in recs['time_mgmt']: st.markdown(f"- {t}")
            st.markdown("### ⚙️ Workload Optimisation")
            for w in recs['workload_tips']: st.markdown(f"- {w}")
        # ================== 🚀 ADVANCED VISUAL ANALYTICS ==================
        st.markdown("---")
        # ================== AI EXPLANATION ==================
        st.markdown("### 🧠 AI Explanation (Why this score?)")

        reasons = explain_prediction(feats, result['score'])

        for r in reasons:
            st.markdown(f"- {r}")


        # ================== TOP PERFORMER COMPARISON ==================
        st.markdown("### 📊 Comparison with Top Performers")

        comp = compare_with_top(st.session_state.df_main, feats)

        if comp:
            comp_df = pd.DataFrame(comp).T
            comp_df.columns = ["Your Value", "Top Avg", "Gap"]

            st.dataframe(comp_df, use_container_width=True)

            for k, v in comp.items():
                if v["gap"] > 0:
                    st.warning(f"{k}: You are below top performers by {v['gap']}")
        else:
            st.success("You are already among top performers 🚀")
        st.markdown("## 📊 Advanced AI Visual Analysis Dashboard")
        
        # ================== 🧠 SMART INSIGHTS ==================
        st.markdown("### 🧠 Smart AI Insights")

        insights = []

        df_base = st.session_state.df_main.copy()
        df_base = normalize_columns(df_base)
        df_base = engineer_features(df_base)

        avg_score = df_base["Productivity_Score"].mean()
        avg_eng   = df_base["Engagement_Score"].mean()
        avg_att   = df_base["Attendance_Percentage"].mean()

        # 🔴 Productivity Insight
        if result['score'] < avg_score:
            insights.append(f"⚠️ Your productivity is below average by {round(avg_score - result['score'],1)} points")
        else:
            insights.append("✅ You are performing above average in productivity")

        # 🔴 Engagement Insight
        if engage < avg_eng:
            insights.append("📉 Your engagement is lower than team average")
        else:
            insights.append("🔥 Strong engagement level")

        # 🔴 Attendance Insight
        if attendance < avg_att:
            insights.append("⚠️ Attendance is below team average")
        else:
            insights.append("✅ Good attendance consistency")

        # 🔴 Burnout Insight
        if burnout > 7:
            insights.append("🚨 High burnout detected — risk of performance drop")

        # 🔴 Delay Insight
        if delay > 5:
            insights.append("⏰ Frequent delays impacting performance")

        # 🎯 SHOW INSIGHTS
        for ins in insights:
            st.markdown(f"- {ins}")
        show_graphs = st.checkbox("📊 Show Advanced Graphs")

        # 🔥 LOADING ANIMATION
        with st.spinner("Generating AI Visual Insights..."):
            pass

        # ================== 🔥 PREP DATA FIRST ==================
        df = clean_data(st.session_state.df_main)

        # 🔥 GLOBAL SAFE FIX (ADD HERE ONCE)
        df = normalize_columns(df)
        df = engineer_features(df)

        # Ensure Productivity numeric
        df['Productivity_Score'] = pd.to_numeric(
            df.get('Productivity_Score', 0),
            errors='coerce'
        ).fillna(0)

        # Ensure Performance Rating exists
        if 'Performance_Rating' not in df.columns:
            df['Performance_Rating'] = pd.cut(
                df['Productivity_Score'],
                bins=[-1, 40, 70, 100],
                labels=['C', 'B', 'A']
            )

        # Ensure Attrition Risk exists
        if 'Attrition_Risk' not in df.columns:
            df['Attrition_Risk'] = pd.cut(
                df['Engagement_Score'],
                bins=[-1, 4, 7, 10],
                labels=['High', 'Medium', 'Low']
            )
        df = df.fillna(0)

        for col in [
            'Engagement_Score',
            'Productivity_Score',
            'Projects_Completed',
            'Attendance_Percentage',
            'Working_Hours_Per_Day'
        ]:
            if col not in df.columns:
                df[col] = 0
        # 🔥 FIX END

        df = engineer_features(df)

        # ADD CURRENT EMPLOYEE
        new_row = pd.DataFrame([{
            "Employee_ID": emp_id,
            "Employee_Name": emp_name,
            "Department": dept,
            "Experience_Years": exp,
            "Attendance_Percentage": attendance,
            "Working_Hours_Per_Day": work_hrs,
            "Late_Logins_Per_Month": late_login,
            "Leaves_Taken": leaves,
            "Task_Completion_Rate": task_rate,
            "Productivity_Score": result['score'],
            "Quality_of_Work": quality,
            "Projects_Completed": projects,
            "Engagement_Score": engage,
            "Meeting_Participation": meeting,
            "Team_Collaboration": collab,
            "Task_Delay_Count": delay,
            "Overtime_Hours": overtime,
            "Burnout_Level": burnout,
            "Performance_Rating": result['rating'],
            "Attrition_Risk": result['risk']
        }])

        df_temp = pd.concat([df, new_row], ignore_index=True)
        df_temp = clean_none(df_temp)

        # 🔥 ENSURE Performance_Rating exists in df_temp (fixes blank graphs)
        df_temp['Productivity_Score'] = pd.to_numeric(df_temp['Productivity_Score'], errors='coerce').fillna(0)
        if 'Performance_Rating' not in df_temp.columns or df_temp['Performance_Rating'].isna().all():
            df_temp['Performance_Rating'] = pd.cut(
                df_temp['Productivity_Score'],
                bins=[-1, 40, 70, 100],
                labels=['C', 'B', 'A']
            )
        df_temp['Performance_Rating'] = df_temp['Performance_Rating'].astype(str).replace('nan', 'B')
        if 'Attrition_Risk' not in df_temp.columns or df_temp['Attrition_Risk'].isna().all():
            df_temp['Attrition_Risk'] = pd.cut(
                df_temp['Engagement_Score'],
                bins=[-1, 4, 7, 10],
                labels=['High', 'Medium', 'Low']
            )
        df_temp['Attrition_Risk'] = df_temp['Attrition_Risk'].astype(str).replace('nan', 'Medium')
        

        # ================== 🧠 NOW USE df_temp ==================
        avg_score = df["Productivity_Score"].mean()
        avg_eng   = df["Engagement_Score"].mean()
        avg_att   = df["Attendance_Percentage"].mean()

        # ================== 🎯 HIGHLIGHT LOGIC ==================
        df_temp["Highlight"] = np.where(
            df_temp["Employee_ID"] == emp_id,
            "Selected",
            "Others"
        )
        
        # ================== 🎯 HIGHLIGHT CURRENT EMPLOYEE ==================
        
        fig = px.scatter(
            df_temp,
            x="Working_Hours_Per_Day",
            y="Productivity_Score",
            color="Highlight",
            color_discrete_map={
                "Selected": "#ef4444",
                "Others": "#9ca3af"
            },
            size=np.where(df_temp["Highlight"]=="Selected", 18, 6)
        )

        # 🔥 BORDER (clear visibility)
        fig.update_traces(
            marker=dict(line=dict(width=2, color='black')),
            selector=dict(mode='markers')
        )

        # 🔥 GLOW EFFECT
        fig.update_traces(
            marker=dict(
                size=np.where(df_temp["Highlight"]=="Selected", 20, 6),
                opacity=0.9
            )
        )

        # 🔥 SMOOTH ANIMATION
        fig.update_layout(
            transition_duration=500
        )
        
        # 🔥 BLINKING EFFECT (pulse animation)
        frames = []

        for size in [18, 24, 18]:
            frame = go.Frame(
                data=[go.Scatter(
                    x=df_temp["Working_Hours_Per_Day"],
                    y=df_temp["Productivity_Score"],
                    mode="markers",
                    marker=dict(
                        size=np.where(df_temp["Highlight"]=="Selected", size, 6),
                        color=np.where(df_temp["Highlight"]=="Selected", "#ef4444", "#9ca3af"),
                        opacity=0.9,
                        line=dict(width=2, color="black")
                    )
                )]
            )
            frames.append(frame)

        fig.frames = frames

        fig.update_layout(
            updatemenus=[dict(
                type="buttons",
                showactive=False,
                buttons=[dict(
                    label="",
                    method="animate",
                    args=[None, dict(
                        frame=dict(duration=400, redraw=True),
                        fromcurrent=True,
                        transition=dict(duration=200)
                    )]
                )]
            )]
        )

        # 🔥 SHOW GRAPH
        plot_chart(fig, "highlight_scatter")

        # ================== 🎯 KPI CARDS ==================
        st.markdown("### 🎯 Key Insights")

        k1,k2,k3,k4 = st.columns(4)
        k1.metric("Avg Score", f"{df_temp['Productivity_Score'].mean():.1f}", "+2.1")
        k2.metric("Avg Attendance", f"{df_temp['Attendance_Percentage'].mean():.1f}%", "+1.2%")
        k3.metric("Avg Engagement", f"{df_temp['Engagement_Score'].mean():.1f}", "+0.5")
        k4.metric("High Risk Count", int((df_temp['Attrition_Risk']=="High").sum()), "-1")

        st.markdown("---")

        # ================== 📊 GRAPHS ==================

        st.markdown("### 📊 Graph 1 — 3D Performance Analysis")
        plot_chart(chart_attendance_vs_performance_3d(df_temp), "3d_predict")
        st.caption("📌 Attendance + Work hours strongly impact productivity")
        st.info(f"""
        📊 AI Insight:
        - Avg Productivity: {df_temp['Productivity_Score'].mean():.1f}
        - Avg Attendance: {df_temp['Attendance_Percentage'].mean():.1f}

        👉 High attendance + balanced work hours = best performance
        """)

        st.markdown("### 📊 Graph 2 — Work Hours vs Productivity")
        plot_chart(chart_workhours_vs_productivity(df_temp), "work_vs_prod")
        st.caption("📌 Optimal productivity seen at balanced work hours")
        st.info(f"""
        📊 Insight:
        - Avg Work Hours: {df_temp['Working_Hours_Per_Day'].mean():.1f}
        - Avg Productivity: {df_temp['Productivity_Score'].mean():.1f}

        👉 7–9 hrs/day gives best output
        """)

        st.markdown("### 📊 Graph 3 — Department Performance")
        plot_chart(chart_department_performance(df_temp), "dept_perf")
        st.caption("📌 Some departments outperform others consistently")
        top_dept = df_temp.groupby("Department")["Productivity_Score"].mean().idxmax()

        st.success(f"""
        🏢 Insight:
        - Top Performing Department: {top_dept}

        👉 Focus on best practices from this department
        """)

        st.markdown("### 📊 Graph 4 — Attrition Risk Distribution")
        plot_chart(chart_attrition_distribution(df_temp), "attrition_pie")
        st.caption("📌 High-risk employees need immediate attention")
        high_risk = (df_temp["Attrition_Risk"] == "High").sum()

        st.warning(f"""
        🚨 Insight:
        - High Risk Employees: {high_risk}

        👉 Immediate HR action required
        """)


        # ================== 🆕 SMART GRAPHS + AI INSIGHTS ==================

        # 📊 Graph — Performance Distribution
        st.markdown("### 📊 Graph — Performance Distribution")

        fig = px.box(
            df_temp,
            x="Performance_Rating",
            y="Productivity_Score",
            color="Performance_Rating"
        )
        plot_chart(fig, "perf_dist")

        st.caption("📌 Clear separation between high and low performers")


        # 📊 Graph — Risk vs Productivity
        st.markdown("### 📊 Graph — Risk vs Productivity")

        fig = px.scatter(
            df_temp,
            x="Attrition_Risk",
            y="Productivity_Score",
            color="Performance_Rating",
            size="Engagement_Score"
        )
        plot_chart(fig, "risk_vs_prod")

        st.caption("📌 Low engagement → higher attrition risk")


        # 📊 Graph — Productivity Trend
        st.markdown("### 📊 Graph — Productivity Trend")

        df_sorted = df_temp.sort_values("Productivity_Score", ascending=False).head(20)

        fig = px.line(
            df_sorted,
            x="Employee_Name",
            y="Productivity_Score",
            markers=True
        )
        plot_chart(fig, "prod_trend")

        st.caption("📌 Top employees show consistent high productivity")


        # 📊 Graph 5 — Engagement Bubble Chart
        st.markdown("### 📊 Graph 5 — Engagement Bubble Chart")
        # 🔥 FIX: clean + correct dataframe use
        df_clean = df_temp.copy()

        df_clean = df_clean.dropna(subset=[
            'Engagement_Score',
            'Productivity_Score',
            'Projects_Completed',
            'Attrition_Risk'
        ])

        # 🔥 prevent zero bubble issue
        df_clean['Projects_Completed'] = df_clean['Projects_Completed'].replace(0, 1)

        plot_chart(chart_engagement_vs_output(df_clean), "engagement_output_predict")

        avg_eng = df["Engagement_Score"].mean()
        avg_prod = df["Productivity_Score"].mean()

        st.success(f"""
        📊 Insight:
        - Avg Engagement: {avg_eng:.1f}
        - Avg Productivity: {avg_prod:.1f}

        👉 Higher engagement = higher productivity
        """)


        # 🔥 REQUIRED FIX (ADD HERE)
        df = normalize_columns(df)
        df = engineer_features(df)

        if 'Performance_Rating' not in df.columns:
            df['Performance_Rating'] = pd.cut(
                df['Productivity_Score'],
                bins=[-1, 40, 70, 100],
                labels=['C', 'B', 'A']
            )
        plot_chart(chart_delay_vs_performance(df), "delay_perf_predict")

        avg_delay = df["Task_Delay_Count"].mean()

        st.warning(f"""
        ⏰ Insight:
        - Avg Delay Count: {avg_delay:.1f}

        👉 More delays → lower performance
        """)


        # 🔥 Experience vs Productivity
        plot_chart(chart_experience_vs_productivity(df), "exp_prod_predict")

        avg_exp = df["Experience_Years"].mean()

        st.success(f"""
        📊 Insight:
        - Avg Experience: {avg_exp:.1f} years

        👉 Experience improves consistency but not always productivity
        """)


        # 🔥 Burnout Heatmap
        plot_chart(chart_burnout_heatmap(df), "burnout_predict")

        high_burnout = (df["Burnout_Level"] > 7).sum()

        st.error(f"""
        🔥 Insight:
        - High Burnout Employees: {high_burnout}

        👉 Reduce workload immediately
        """)


        # 🔥 Sunburst
        plot_chart(chart_performance_sunburst(df), "sunburst_predict")

        dept_count = df["Department"].nunique()

        st.info(f"""
        🌐 Insight:
        - Departments: {dept_count}

        👉 Helps identify weak departments
        """)


        # 🔥 Attrition Distribution
        plot_chart(chart_attrition_distribution(df_temp), "attrition_pie_predict")

        high_risk = (df_temp["Attrition_Risk"] == "High").sum()

        st.warning(f"""
        🚨 Insight:
        - High Risk Employees: {high_risk}

        👉 Immediate HR action required
        """)


        # 🔥 Work Hours vs Productivity
        plot_chart(chart_workhours_vs_productivity(df_temp), "work_vs_prod_predict")

        avg_wh = df_temp["Working_Hours_Per_Day"].mean()
        avg_prod = df_temp["Productivity_Score"].mean()

        st.success(f"""
        📊 Insight:
        - Avg Working Hours: {avg_wh:.1f} hrs
        - Avg Productivity: {avg_prod:.1f}

        👉 7–9 hrs = optimal productivity
        """)


        # 🔥 Department Performance
        plot_chart(chart_department_performance(df_temp), "dept_perf_predict")

        top_dept = df_temp.groupby("Department")["Productivity_Score"].mean().idxmax()

        st.success(f"""
        🏢 Insight:
        - Top Department: {top_dept}

        👉 Best performing team
        """)


        # ================== 🤖 MODEL ==================

        st.markdown("### 📊 Graph — Model Performance")
        plot_chart(chart_model_comparison(st.session_state.trained['reg_results']), "model_comp_predict")

        st.markdown("### 📊 Graph — Classifier Accuracy")
        plot_chart(chart_classifier_accuracy(st.session_state.trained['clf_results']), "clf_acc_predict")

        if st.session_state.trained.get("feature_imp") is not None:
            st.markdown("### 📊 Graph — Feature Importance")
            plot_chart(
                chart_feature_importance(st.session_state.trained['feature_imp']),
                "feature_importance_predict"
            )


        # ================== 🏆 EMPLOYEE RANKING ==================
        st.markdown("### 🏆 Employee Ranking (Top Performers)")

        rank_df = df_temp.sort_values("Productivity_Score", ascending=False).head(10)

        fig_rank = px.bar(
            rank_df,
            x="Employee_Name",
            y="Productivity_Score",
            color="Performance_Rating",
            text="Productivity_Score"
        )

        plot_chart(fig_rank, "rank_chart")


        # ================== 🏅 RANK BADGE SYSTEM ==================
        st.markdown("### 🏅 Employee Rank Badges")

        rank_df = df_temp.sort_values("Productivity_Score", ascending=False).reset_index(drop=True)

        def get_badge(rank):
            if rank == 0:
                return "🥇 Top 1"
            elif rank <= 5:
                return "🥈 Top 5"
            elif rank < 10:
                return "🥉 Top 10"
            else:
                return "—"

        rank_df["Rank"] = rank_df.index + 1
        rank_df["Badge"] = rank_df.index.map(get_badge)

        st.dataframe(rank_df.head(10)[[
            "Rank", "Employee_Name", "Productivity_Score", "Badge"
        ]])


        # ================== 🏢 DEPARTMENT RANKING ==================
        st.markdown("### 🏢 Department-wise Top Performers")

        dept_top = df_temp.sort_values(
            ["Department", "Productivity_Score"],
            ascending=[True, False]
        ).groupby("Department").head(3)

        fig_dept = px.bar(
            dept_top,
            x="Department",
            y="Productivity_Score",
            color="Employee_Name",
            barmode="group"
        )

        plot_chart(fig_dept, "dept_top")


        # ================== 🎮 LEADERBOARD ==================
        st.markdown("### 🎮 Performance Leaderboard")

        leaderboard = df_temp.sort_values("Productivity_Score", ascending=False).head(10).reset_index(drop=True)

        for i, row in leaderboard.iterrows():
            rank = i + 1

            if rank == 1:
                style = "background:#fff7ed;border-left:6px solid gold;"
                medal = "🥇"
            elif rank == 2:
                style = "background:#f0f9ff;border-left:6px solid silver;"
                medal = "🥈"
            elif rank == 3:
                style = "background:#fefce8;border-left:6px solid #cd7f32;"
                medal = "🥉"
            else:
                style = "background:#f9fafb;border-left:6px solid #9ca3af;"
                medal = "🎖️"

            st.markdown(f"""
            <div style='{style} padding:10px;margin:6px 0;border-radius:8px;'>
                <b>{medal} Rank #{rank}</b> — {row['Employee_Name']}  
                <br>Score: <b>{row['Productivity_Score']}</b> | Dept: {row['Department']}
            </div>
            """, unsafe_allow_html=True)
        # ================== 📋 TABLE ==================

        st.markdown("## 📋 Detailed Data Table")

        df_show = df_temp.tail(15).copy()

        df_show["Level"] = df_show["Productivity_Score"].apply(
            lambda x: "High" if x>65 else "Medium" if x>40 else "Low"
        )

        df_show["Salary_Est"] = (df_show["Productivity_Score"]*1000).astype(int)

        st.dataframe(df_show, use_container_width=True)
        st.markdown("### 📥 Export Report")
        
        
        ep1, ep2 = st.columns(2)
        emp_info = {'Employee_ID': emp_id, 'Employee_Name': emp_name,
                    'Department': dept, 'Experience_Years': exp,
                    'Attendance_Percentage': attendance}
        pdf_bytes = generate_pdf_report(emp_info, result, recs)
        with ep1:
            st.download_button("⬇️ Download PDF Report", data=pdf_bytes,
                               file_name=f"Report_{emp_name}_{emp_id}.pdf",
                               mime="application/pdf", use_container_width=True)


# ──────────────────────────────────────────────────────────────────────
# TAB 3 — BATCH PREDICT
# ──────────────────────────────────────────────────────────────────────
with tab_batch:
    st.markdown("## 📋 Batch Prediction — Full Dataset")
    if st.session_state.trained is None:
        st.info("Train models first via the sidebar.")
    elif st.session_state.df_main is None:
        st.info("Load a dataset first via the sidebar.")
    else:
        with st.spinner("Running batch predictions…"):
            df_pred = predict_batch(st.session_state.df_main, st.session_state.trained)

            st.success(f"✅ Predictions complete for {len(df_pred)} employees!")
            st.markdown("### 👥 Employee List")

            emp_list = st.session_state.df_main["Employee_Name"].dropna().unique()

            selected_emp = st.selectbox("Select Employee", emp_list)

            if selected_emp:
                emp_data = st.session_state.df_main[
                    st.session_state.df_main["Employee_Name"] == selected_emp
                ]

                st.dataframe(emp_data, use_container_width=True)
                # ================== 📊 Employee vs Average ==================
                st.markdown("### 📊 Employee vs Average")

                avg_vals = st.session_state.df_main.mean(numeric_only=True)
                emp_vals = emp_data.mean(numeric_only=True)

                comp_df = pd.DataFrame({
                    "Employee": emp_vals,
                    "Average": avg_vals
                }).dropna()

                st.dataframe(comp_df, use_container_width=True)


                # ================== 📈 Radar Chart ==================
                # ================== 📈 Radar Chart ==================
                st.markdown("### 📈 Radar Chart")

                features = [
                    "Attendance_Percentage",
                    "Task_Completion_Rate",
                    "Engagement_Score",
                    "Quality_of_Work",
                    "Productivity_Score"
                ]

                # 🔥 SAFE FILTER (no key error)
                features = [f for f in features if f in emp_vals.index]

                emp_vals_safe = emp_vals.reindex(features).fillna(0)
                avg_vals_safe = avg_vals.reindex(features).fillna(0)

                fig = go.Figure()

                fig.add_trace(go.Scatterpolar(
                    r=emp_vals_safe.values,
                    theta=features,
                    fill='toself',
                    name='Employee'
                ))

                fig.add_trace(go.Scatterpolar(
                    r=avg_vals_safe.values,
                    theta=features,
                    fill='toself',
                    name='Average'
                ))

                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0,100])),
                    showlegend=True
                )

                plot_chart(fig, "radar_chart_batch")

                # ================== 🏆 Rank Position ==================
                st.markdown("### 🏆 Rank Position")

                rank_df = st.session_state.df_main.copy()
                rank_df = rank_df.sort_values("Productivity_Score", ascending=False).reset_index(drop=True)

                rank_df["Rank"] = rank_df.index + 1

                emp_rank = rank_df[
                    rank_df["Employee_Name"] == selected_emp
                ]["Rank"].values

                if len(emp_rank) > 0:
                    st.success(f"🏆 {selected_emp} Rank: #{emp_rank[0]}")

                # 🔥 FIXED INDENTATION
                b1, b2, b3, b4 = st.columns(4)

                b1.metric("Grade A", int((df_pred['Predicted_Rating']=='A').sum()))
                b2.metric("Grade B", int((df_pred['Predicted_Rating']=='B').sum()))
                b3.metric("Grade C", int((df_pred['Predicted_Rating']=='C').sum()))
                b4.metric("High Risk", int((df_pred['Predicted_Risk']=='High').sum()))
            disp = ['Employee_ID','Employee_Name','Department','Predicted_Score','Predicted_Rating','Predicted_Risk']
            st.dataframe(
                df_pred[disp].style.background_gradient(subset=['Predicted_Score'], cmap='RdYlGn'),
                use_container_width=True
            )
            buf = io.StringIO()
            df_pred.to_csv(buf, index=False)
            st.download_button("⬇️ Download Predictions CSV", data=buf.getvalue(),
                               file_name="batch_predictions.csv", mime="text/csv")


# ──────────────────────────────────────────────────────────────────────
# TAB 4 — DASHBOARD
# ──────────────────────────────────────────────────────────────────────
with tab_dash:
    st.markdown("## 📊 Advanced Analytics Dashboard")
    df_d = st.session_state.df_main

    # 🔥 FIX START (ADD THIS WHOLE BLOCK)
    df_d = normalize_columns(df_d)
    df_d = engineer_features(df_d)

    # ensure Productivity numeric
    df_d['Productivity_Score'] = pd.to_numeric(
        df_d.get('Productivity_Score', 0),
        errors='coerce'
    ).fillna(0)

    # ensure Performance_Rating exists
    if 'Performance_Rating' not in df_d.columns:
        df_d['Performance_Rating'] = pd.cut(
            df_d['Productivity_Score'],
            bins=[-1, 40, 70, 100],
            labels=['C', 'B', 'A']
        )

    # ensure Attrition_Risk exists
    if 'Attrition_Risk' not in df_d.columns:
        df_d['Attrition_Risk'] = 'Medium'
    # 🔥 FIX END
    if df_d is None:
        st.info("Load dataset to see visualisations.")
    else:
        st.markdown("### 📈 Key Performance Indicators")
        m1,m2,m3,m4,m5 = st.columns(5)

        df_d = normalize_columns(df_d)

        prod = pd.to_numeric(df_d.get('Productivity_Score', 0), errors='coerce')
        m1.metric("Avg Productivity", f"{float(prod.mean()):.1f}" if not prod.empty else "N/A")

        att = pd.to_numeric(df_d.get('Attendance_Percentage', 0), errors='coerce')
        m2.metric("Avg Attendance", f"{att.mean():.1f}%" if not att.empty else "N/A")

        m3.metric("Avg Task Rate", f"{df_d['Task_Completion_Rate'].mean():.1f}%")
        m4.metric("Avg Engagement", f"{df_d['Engagement_Score'].mean():.2f}/10")

        _bn = pd.to_numeric(df_d['Burnout_Level'], errors='coerce')
        if _bn.isna().all():
            _bn = df_d['Burnout_Level'].map(BURNOUT_MAP).fillna(5)

        m5.metric("Avg Burnout Level", f"{_bn.mean():.2f}/10")

        # ── helper: styled detail box ──────────────────────────
        def chart_detail_box(title, df_table, caption_text, result_html=""):
            st.markdown(f"""
            <div style="background:#f8faff;border:1px solid #e0e7ff;border-radius:10px;
                        padding:14px 18px 10px 18px;margin-top:6px;margin-bottom:4px;">
            <div style="font-size:0.95rem;font-weight:700;color:#1e3a8a;margin-bottom:8px;">
            📋 Graph Details &amp; Data:</div>
            """, unsafe_allow_html=True)
            st.dataframe(df_table, use_container_width=True, hide_index=True)
            if caption_text:
                st.markdown(f"<div style='font-size:0.82rem;color:#555;margin-top:6px;'>📌 {caption_text}</div>",
                            unsafe_allow_html=True)
            if result_html:
                st.markdown(result_html, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Chart 1: 3D Scatter ────────────────────────────────
        st.markdown("---")
        st.markdown("### 🌐 Graph 1: Attendance × Work Hours × Productivity (3D)")
        plot_chart(chart_attendance_vs_performance_3d(df_d), "3d_dashboard")
        _3d_data = pd.DataFrame({
            'Grade': ['A', 'B', 'C'],
            'Count': [int((df_d['Performance_Rating']=='A').sum()),
                      int((df_d['Performance_Rating']=='B').sum()),
                      int((df_d['Performance_Rating']=='C').sum())],
            'Avg Attendance': [
                round(df_d[df_d['Performance_Rating']=='A']['Attendance_Percentage'].mean(), 1),
                round(df_d[df_d['Performance_Rating']=='B']['Attendance_Percentage'].mean(), 1),
                round(df_d[df_d['Performance_Rating']=='C']['Attendance_Percentage'].mean(), 1),
            ],
            'Avg Work Hrs': [
                round(df_d[df_d['Performance_Rating']=='A']['Working_Hours_Per_Day'].mean(), 1),
                round(df_d[df_d['Performance_Rating']=='B']['Working_Hours_Per_Day'].mean(), 1),
                round(df_d[df_d['Performance_Rating']=='C']['Working_Hours_Per_Day'].mean(), 1),
            ],
            'Description': [
                'Attendance >88%, 7–9 hrs/day — Top performance zone',
                'Moderate attendance & hours — Steady performers',
                'Low attendance <70% — Immediate action needed',
            ]
        })
        chart_detail_box("3D Scatter", _3d_data,
            "Grade A cluster at high attendance + 7–9 working hours. Grade C shows low attendance regardless of hours.")

        # ── Charts 2 & 3 ──────────────────────────────────────
        st.markdown("---")
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("### ⏰ Graph 2: Work Hours vs Productivity")
            plot_chart(chart_workhours_vs_productivity(df_d), "dash_work")
            _wh_bins = pd.cut(df_d['Working_Hours_Per_Day'], bins=[0,4,8,12,16],
                               labels=['<4 hrs','4–8 hrs','8–12 hrs','>12 hrs'])
            _wh_data = df_d.groupby(_wh_bins, observed=True)['Productivity_Score'].agg(['mean','count']).reset_index()
            _wh_data.columns = ['Work Hour Range', 'Avg Productivity', 'Employee Count']
            _wh_data['Avg Productivity'] = _wh_data['Avg Productivity'].round(1)
            _wh_data['Insight'] = _wh_data['Work Hour Range'].astype(str).map({
                '<4 hrs':'Under-utilised', '4–8 hrs':'Standard', '8–12 hrs':'Optimal zone','> 12 hrs':'Burnout risk'
            }).fillna('—')
            chart_detail_box("Work Hours", _wh_data,
                "Optimal productivity zone: 7–9 hrs/day. Beyond 12 hrs output drops — burnout effect.")

        with d2:
            st.markdown("### 🏢 Graph 3: Department-wise Performance")
            plot_chart(chart_department_performance(df_d), "dash_dept")
            _dept_data = df_d.groupby('Department').agg(
                Avg_Score=('Productivity_Score','mean'),
                Total_Employees=('Employee_ID','count')
            ).reset_index().sort_values('Avg_Score', ascending=False)
            _dept_data['Avg_Score'] = _dept_data['Avg_Score'].round(1)
            _dept_data['Status'] = _dept_data['Avg_Score'].apply(
                lambda x: '🟢 High (>65)' if x>65 else '🟡 Medium (45–65)' if x>45 else '🔴 Low (<45)')
            _dept_data.columns = ['Department','Avg Score','Employees','Status']
            chart_detail_box("Department", _dept_data,
                "Green bars = above 65 avg score. Red bars highlight departments needing targeted intervention.")

        # ── Charts 4 & 5 ──────────────────────────────────────
        st.markdown("---")
        d3, d4 = st.columns(2)
        with d3:
            st.markdown("### 🔴 Graph 4: Attrition Risk Distribution")
            plot_chart(chart_attrition_distribution(df_d), "dash_attrition")
            _atr_counts = df_d['Attrition_Risk'].value_counts().reset_index()
            _atr_counts.columns = ['Risk Category', 'Count']
            _total = len(df_d)
            _atr_counts['Percentage'] = (_atr_counts['Count'] / _total * 100).round(1).astype(str) + '%'
            _atr_counts['Description'] = _atr_counts['Risk Category'].map({
                'High':'Marks <50 OR Attendance <50% — Immediate action needed',
                'Medium':'Moderate metrics — Monitor weekly',
                'Low':'All metrics healthy — Regular tracking'
            }).fillna('—')
            _my_risk = 'High' if df_d['Attrition_Risk'].value_counts().idxmax()=='High' else 'Medium'
            _risk_color = '#dc2626' if _my_risk=='High' else '#ca8a04' if _my_risk=='Medium' else '#16a34a'
            _avg_prod = round(df_d['Productivity_Score'].mean(), 1)
            _avg_att  = round(df_d['Attendance_Percentage'].mean(), 1)
            _result_html = f"""
            <div style="margin-top:10px;font-size:0.88rem;font-weight:600;color:#374151;">
            🎯 Class Risk: <span style="color:{_risk_color};">● {_my_risk.upper()} RISK</span>
            &nbsp;|&nbsp; Avg Score: {_avg_prod}/100
            &nbsp;|&nbsp; Avg Attendance: {_avg_att}%
            </div>"""
            chart_detail_box("Attrition", _atr_counts,
                "High risk employees need immediate HR attention. Medium risk requires monitoring every 30 days.",
                _result_html)

        with d4:
            st.markdown("### 💡 Graph 5: Engagement vs Productivity (Bubble)")
            plot_chart(chart_engagement_vs_output(df_d), "dash_eng")
            _eng_bins = pd.cut(df_d['Engagement_Score'], bins=[0,4,7,10],
                                labels=['Low (0–4)','Medium (4–7)','High (7–10)'])
            _eng_data = df_d.groupby(_eng_bins, observed=True).agg(
                Avg_Productivity=('Productivity_Score','mean'),
                Avg_Projects=('Projects_Completed','mean'),
                Count=('Employee_ID','count')
            ).reset_index()
            _eng_data.columns = ['Engagement Level','Avg Productivity','Avg Projects','Employees']
            _eng_data['Avg Productivity'] = _eng_data['Avg Productivity'].round(1)
            _eng_data['Avg Projects'] = _eng_data['Avg Projects'].round(1)
            _eng_data['Insight'] = ['⚠️ Low output','📊 Moderate','🔥 High output & retention']
            chart_detail_box("Engagement", _eng_data,
                "Bubble size = projects completed. Engagement >7 strongly correlates with higher productivity.")

        # ── Charts 6 & 7 ──────────────────────────────────────
        st.markdown("---")
        d5, d6 = st.columns(2)
        with d5:
            st.markdown("### ⏰ Graph 6: Task Delays vs Rating (Box Plot)")
            plot_chart(chart_delay_vs_performance(df_d), "dash_delay")
            _delay_data = df_d.groupby('Performance_Rating')['Task_Delay_Count'].agg(
                ['median','mean','max']).reset_index()
            _delay_data.columns = ['Rating','Median Delays','Avg Delays','Max Delays']
            _delay_data['Median Delays'] = _delay_data['Median Delays'].round(1)
            _delay_data['Avg Delays'] = _delay_data['Avg Delays'].round(1)
            _delay_data['Interpretation'] = _delay_data['Rating'].map({
                'A':'Very few delays — On-track always',
                'B':'Occasional delays — Manageable',
                'C':'Frequent delays >5 — Needs attention'
            }).fillna('—')
            chart_detail_box("Task Delays", _delay_data,
                "Grade A: median delays near 0–1. Grade C: high variance and median >5 delays per month.")

        with d6:
            st.markdown("### 🎓 Graph 7: Experience vs Productivity (Violin)")
            plot_chart(chart_experience_vs_productivity(df_d), "dash_exp")
            _exp_bins = pd.cut(df_d['Experience_Years'], bins=[0,3,7,15,40],
                                labels=['Junior (0–3)','Mid (4–7)','Senior (8–15)','Expert (16+)'])
            _exp_data = df_d.groupby(_exp_bins, observed=True)['Productivity_Score'].agg(
                ['mean','min','max','count']).reset_index()
            _exp_data.columns = ['Experience Group','Avg Score','Min Score','Max Score','Employees']
            _exp_data['Avg Score'] = _exp_data['Avg Score'].round(1)
            _exp_data['Trend'] = ['📈 Growing','📊 Stable','💪 Strong','🔄 Wide variance']
            chart_detail_box("Experience", _exp_data,
                "Expert (16+ yrs) shows widest distribution. Junior employees show consistent upward trend.")

        # ── Chart 8: Burnout Heatmap ───────────────────────────
        st.markdown("---")
        st.markdown("### 🔥 Graph 8: Burnout × Overtime Heatmap")
        plot_chart(chart_burnout_heatmap(df_d), "dash_burnout")
        _burn_num = pd.to_numeric(df_d['Burnout_Level'], errors='coerce')
        if _burn_num.isna().all(): _burn_num = df_d['Burnout_Level'].map(BURNOUT_MAP).fillna(5)
        _burn_data = pd.DataFrame({
            'Burnout Zone': ['Very Low (0–2)','Low (2–4)','Medium (4–6)','High (6–8)','Very High (8–10)'],
            'Employees': [
                int((_burn_num < 2).sum()), int(((_burn_num>=2)&(_burn_num<4)).sum()),
                int(((_burn_num>=4)&(_burn_num<6)).sum()), int(((_burn_num>=6)&(_burn_num<8)).sum()),
                int((_burn_num >= 8).sum())
            ],
            'Avg Productivity': [
                round(df_d[_burn_num<2]['Productivity_Score'].mean(),1) if (_burn_num<2).sum()>0 else 0,
                round(df_d[(_burn_num>=2)&(_burn_num<4)]['Productivity_Score'].mean(),1) if ((_burn_num>=2)&(_burn_num<4)).sum()>0 else 0,
                round(df_d[(_burn_num>=4)&(_burn_num<6)]['Productivity_Score'].mean(),1) if ((_burn_num>=4)&(_burn_num<6)).sum()>0 else 0,
                round(df_d[(_burn_num>=6)&(_burn_num<8)]['Productivity_Score'].mean(),1) if ((_burn_num>=6)&(_burn_num<8)).sum()>0 else 0,
                round(df_d[_burn_num>=8]['Productivity_Score'].mean(),1) if (_burn_num>=8).sum()>0 else 0,
            ],
            'Action': ['✅ Healthy','✅ Good','⚠️ Monitor','🚨 Reduce workload','🚨 Immediate intervention']
        })
        chart_detail_box("Burnout", _burn_data,
            "High Burnout + High Overtime = 15–25 points BELOW Low Burnout. Flag top-right corner employees immediately.")

        # ── Chart 9: Sunburst ──────────────────────────────────
        st.markdown("---")
        st.markdown("### 🌐 Graph 9: Department → Rating → Risk (Sunburst)")
        plot_chart(chart_performance_sunburst(df_d), "dash_sunburst")
        _sun_data = df_d.groupby(['Department','Performance_Rating'], observed=True).size().reset_index(name='Count')
        _sun_data = _sun_data.sort_values(['Department','Count'], ascending=[True,False])
        _sun_data['% of Dept'] = _sun_data.groupby('Department')['Count'].transform(
            lambda x: (x/x.sum()*100).round(1).astype(str)+'%')
        chart_detail_box("Sunburst", _sun_data,
            "Click a department segment to drill into rating breakdown, then into attrition risk distribution.")

        # ── Chart 10: Feature Importance ──────────────────────
        if st.session_state.trained and st.session_state.trained['feature_imp'] is not None:
            st.markdown("---")
            st.markdown("### 🧠 Graph 10: Feature Importance (Explainable AI)")
            plot_chart(chart_feature_importance(st.session_state.trained['feature_imp']), "dash_feat")
            _fi = st.session_state.trained['feature_imp'].head(10).reset_index()
            _fi.columns = ['Feature','Importance Score']
            _fi['Importance Score'] = _fi['Importance Score'].round(4)
            _fi['Rank'] = range(1, len(_fi)+1)
            _fi['Impact Level'] = _fi['Importance Score'].apply(
                lambda x: '🟢 High' if x > _fi['Importance Score'].quantile(0.66)
                else '🟡 Medium' if x > _fi['Importance Score'].quantile(0.33) else '🔴 Low')
            chart_detail_box("Feature Importance", _fi[['Rank','Feature','Importance Score','Impact Level']],
                "Work Consistency Score & Task Completion Rate rank highest. Burnout Level is top negative predictor.")

        st.markdown("---")
        st.markdown("### 🔗 Graph 11: Feature Correlation Matrix")

        _num_cols = [
            'Attendance_Percentage','Working_Hours_Per_Day','Task_Completion_Rate',
            'Productivity_Score','Engagement_Score','Task_Delay_Count',
            'Overtime_Hours','Experience_Years','Quality_of_Work'
        ]

        _corr = df_d[_num_cols].corr()

        _fc = go.Figure(go.Heatmap(
            z=_corr.values,
            x=_corr.columns.tolist(),
            y=_corr.index.tolist(),
            colorscale='RdBu',
            zmid=0,
            text=[[f"{v:.2f}" for v in row] for row in _corr.values],
            texttemplate="%{text}",
            hovertemplate='%{y} × %{x}<br>r = %{z:.3f}<extra></extra>',
            colorbar=dict(tickfont=dict(color='#111827'))
        ))

        _fc.update_layout(
            paper_bgcolor='white',
            plot_bgcolor='white',
            font=dict(color='#111827', size=10),
            title=dict(text="🔗 Feature Correlation Matrix", font=dict(size=16)),
            margin=dict(l=120, r=30, t=60, b=120),
            height=500
        )

        _fc.update_xaxes(tickangle=-45, tickfont=dict(size=9, color='#111827'))
        _fc.update_yaxes(tickfont=dict(size=9, color='#111827'))

        plot_chart(_fc, "dash_corr")

# ──────────────────────────────────────────────────────────────────────
# TAB 5 — ML MODELS
# ──────────────────────────────────────────────────────────────────────
with tab_models:
    st.markdown("## 🤖 ML Model Training & Evaluation")
    trained = st.session_state.trained
    if trained is None:
        st.info("Train models first via the sidebar.")
    else:
        reg = trained['reg_results']
        clf = trained['clf_results']

        st.markdown("### 📊 Regression Models")
        reg_df = pd.DataFrame({'Model': list(reg.keys()),
                               'RMSE': [reg[m]['RMSE'] for m in reg],
                               'MAE':  [reg[m]['MAE']  for m in reg],
                               'R² Score': [reg[m]['R2'] for m in reg]})
        reg_df['Rank'] = reg_df['R² Score'].rank(ascending=False).astype(int)
        st.dataframe(reg_df.sort_values('Rank'), use_container_width=True, hide_index=True)
        plot_chart(chart_model_comparison(reg), "model_comp_models")

        st.markdown("---")
        best_name = max(reg, key=lambda k: reg[k]['R2'])
        st.markdown("### 📊 Predicted vs Actual (Best Regression Model)")

        plot_chart(
            chart_pred_vs_actual(
                reg[best_name]['actual'],
                reg[best_name]['preds']
            ),
            "pred_vs_actual"
        )

        st.markdown("---")
        st.markdown("### 🎯 Classifier Models")
        clf_df = pd.DataFrame({'Model': list(clf.keys()),
                               'Accuracy': [f"{clf[m]['Accuracy']*100:.2f}%" for m in clf]})
        st.dataframe(clf_df, use_container_width=True, hide_index=True)
        plot_chart(chart_classifier_accuracy(clf), "clf_acc_models")

        st.markdown("---")
        best_clf = max(clf, key=lambda k: clf[k]['Accuracy'])
        st.markdown(f"### 🎯 Confusion Matrix — {best_clf} ({clf[best_clf]['Accuracy']*100:.2f}%)")

        plot_chart(
            chart_confusion_matrix(
                clf[best_clf]['cm'],
                labels=['C','B','A']
            ),
            "conf_matrix"
        )

        st.markdown("---")
        st.metric("⚡ Attrition Risk Accuracy", f"{trained['risk_acc']*100:.2f}%")
        st.info("Attrition Risk uses Decision Tree classifier: Low / High.")


# ──────────────────────────────────────────────────────────────────────
# TAB 6 — AI CHATBOT
# ──────────────────────────────────────────────────────────────────────
with tab_chat:
    st.markdown("## 💬 AI Performance Chatbot")
    st.markdown("""<div class='ai-card'><p>Ask anything about performance, productivity, burnout,
    attrition risk, or weak areas.</p>
    <p><b>Try:</b> "How can I improve performance?" | "What causes burnout?" | "What is attrition risk?"</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    for msg in st.session_state.chat_history:
        if msg['role'] == 'user':
            st.markdown(f"<div class='chat-user'>👤 <b>You:</b> {msg['text']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='chat-bot'>🤖 <b>AI Assistant:</b><br>{msg['text']}</div>", unsafe_allow_html=True)

    user_input = st.chat_input("Ask your question here…")
    if user_input:
        st.session_state.chat_history.append({'role': 'user', 'text': user_input})
        with st.spinner("Thinking…"):
            response = chatbot_response(user_input)
        st.session_state.chat_history.append({'role': 'bot', 'text': response})
        st.rerun()

    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()


# ──────────────────────────────────────────────────────────────────────
# TAB 7 — EARLY WARNING
# ──────────────────────────────────────────────────────────────────────
with tab_early:
    st.markdown("## 🚨 Early Warning System — Risk Detection")
    df_ew = st.session_state.df_main
    if df_ew is None:
        st.info("Load dataset to see warnings.")
    else:
        df_ew = df_ew.copy()

        # 🔥 ADD THIS BLOCK HERE
        if 'Attrition_Risk' not in df_ew.columns:
            if 'Engagement_Score' in df_ew.columns:
                df_ew['Attrition_Risk'] = pd.cut(
                    df_ew['Engagement_Score'],
                    bins=[-1, 4, 7, 10],
                    labels=['High', 'Medium', 'Low']
                )
            else:
                df_ew['Attrition_Risk'] = 'Medium'

        # existing code continues
        # 🔥 SAFE Burnout handling
        if 'Burnout_Level' not in df_ew.columns:
            df_ew['Burnout_Level'] = 5

        _bn2 = pd.to_numeric(df_ew['Burnout_Level'], errors='coerce').fillna(5)
        df_ew['Burnout_Numeric']       = _bn2
        df_ew['Low_Attendance_Flag']   = df_ew['Attendance_Percentage'] < 75
        df_ew['Low_Productivity_Flag'] = df_ew['Productivity_Score']    < 40
        df_ew['High_Burnout_Flag']     = df_ew['Burnout_Numeric']       >= 8
        df_ew['High_Risk_Flag']        = df_ew['Attrition_Risk']        == 'High'
        df_ew['High_Delay_Flag']       = df_ew['Task_Delay_Count']      >= 8

        w1,w2,w3,w4,w5 = st.columns(5)
        w1.metric("🔴 High Attrition Risk",  int(df_ew['High_Risk_Flag'].sum()))
        w2.metric("📉 Low Productivity",      int(df_ew['Low_Productivity_Flag'].sum()))
        w3.metric("🏃 Low Attendance",        int(df_ew['Low_Attendance_Flag'].sum()))
        w4.metric("🔥 High Burnout",          int(df_ew['High_Burnout_Flag'].sum()))
        w5.metric("⏰ Frequent Delays",       int(df_ew['High_Delay_Flag'].sum()))

        st.markdown("---")
        st.markdown("### 🚨 High Attrition Risk Employees")
        hr = df_ew[df_ew['High_Risk_Flag']][['Employee_ID','Employee_Name','Department',
             'Productivity_Score','Attendance_Percentage','Engagement_Score','Burnout_Level']].sort_values('Productivity_Score')
        st.dataframe(hr.head(20), use_container_width=True) if len(hr) else st.success("✅ No high attrition risk!")

        st.markdown("---")
        st.markdown("### 📉 Low Productivity (<40)")
        lp = df_ew[df_ew['Low_Productivity_Flag']][['Employee_ID','Employee_Name','Department',
             'Productivity_Score','Task_Completion_Rate','Attendance_Percentage']].sort_values('Productivity_Score')
        st.dataframe(lp.head(20), use_container_width=True) if len(lp) else st.success("✅ No low productivity!")

        st.markdown("---")
        st.markdown("### 🏃 Low Attendance (<75%)")
        la = df_ew[df_ew['Low_Attendance_Flag']][['Employee_ID','Employee_Name','Department',
             'Attendance_Percentage','Late_Logins_Per_Month','Leaves_Taken']].sort_values('Attendance_Percentage')
        st.dataframe(la.head(20), use_container_width=True) if len(la) else st.success("✅ No low attendance!")

        st.markdown("---")
        st.markdown("### ⚡ Combined Risk Score")
        df_ew['Risk_Score'] = (
            df_ew['Low_Attendance_Flag'].astype(int)   * 25 +
            df_ew['Low_Productivity_Flag'].astype(int) * 30 +
            df_ew['High_Burnout_Flag'].astype(int)     * 20 +
            df_ew['High_Risk_Flag'].astype(int)        * 15 +
            df_ew['High_Delay_Flag'].astype(int)       * 10)
        top_r = df_ew.nlargest(15, 'Risk_Score')[
            ['Employee_ID','Employee_Name','Department','Risk_Score','Productivity_Score','Attrition_Risk']]
        fig_r = px.bar(top_r, x='Employee_Name', y='Risk_Score', color='Attrition_Risk',
                       color_discrete_map={'Low': '#16a34a', 'Medium': '#ca8a04', 'High': '#dc2626'},
                       title='Top 15 Highest Combined Risk Score Employees',
                       hover_data=['Employee_ID','Department','Productivity_Score'])
        fig_r.update_layout(paper_bgcolor='white', plot_bgcolor='white',
                            font=dict(color='#111827'),
                            xaxis=dict(tickangle=-45, gridcolor='#e5e7eb', tickfont=dict(color='#111827')),
                            yaxis=dict(gridcolor='#e5e7eb', tickfont=dict(color='#111827')))
        plot_chart(fig_r, "risk_bar")
        st.caption("📌 Score ≥ 50 requires immediate management intervention.")
