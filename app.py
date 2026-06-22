import sys
sys.path.insert(0, ".")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.helpers import load_dataset, save_new_profile, format_income, DATA_PATH
from models.recommender import VibeRecommender

st.set_page_config(page_title="Man MilaaP 💘", page_icon="💘", layout="wide")

st.markdown("""
<style>
html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }
.profile-card { background:white; border:1px solid #e5e7eb; border-radius:16px; padding:20px 24px; margin-bottom:18px; box-shadow:0 1px 4px rgba(0,0,0,0.06); }
.match-card { background:white; border:1px solid #e5e7eb; border-radius:14px; padding:16px 20px; margin-bottom:14px; position:relative; box-shadow:0 1px 3px rgba(0,0,0,0.05); }
.match-card h4 { margin:0 0 2px 0; font-size:16px; color:#111; }
.score-badge { display:inline-block; padding:4px 12px; border-radius:20px; font-size:13px; font-weight:600; }
.score-high { background:#E1F5EE; color:#085041; }
.score-mid  { background:#EEEDFE; color:#3C3489; }
.score-low  { background:#FAEEDA; color:#633806; }
.tag { display:inline-block; padding:3px 10px; border-radius:20px; font-size:12px; margin:2px; }
.tag-purple { background:#EEEDFE; color:#3C3489; }
.tag-teal   { background:#E1F5EE; color:#085041; }
.tag-amber  { background:#FAEEDA; color:#633806; }
.stat-pill  { background:#f3f4f6; border-radius:8px; padding:6px 12px; font-size:13px; text-align:center; color:#374151; display:inline-block; margin:3px; }
.stat-pill span { display:block; font-size:11px; color:#9ca3af; margin-bottom:2px; }
.section-title { font-size:18px; font-weight:600; color:#111; margin:24px 0 12px 0; border-left:4px solid #534AB7; padding-left:10px; }
.rank { position:absolute; top:14px; right:16px; background:#534AB7; color:white; border-radius:50%; width:28px; height:28px; display:flex; align-items:center; justify-content:center; font-size:12px; font-weight:700; }
.progress-wrap { background:#f3f4f6; border-radius:6px; height:8px; margin:4px 0 10px 0; overflow:hidden; }
.progress-fill { height:100%; border-radius:6px; background:linear-gradient(90deg,#534AB7,#9F99E8); }
.divider { border:none; border-top:1px solid #f3f4f6; margin:12px 0; }
.why-card { background:#F8F7FF; border:1px solid #CECBF6; border-radius:12px; padding:14px 18px; margin-top:10px; }
.why-card h5 { margin:0 0 8px 0; font-size:13px; color:#534AB7; font-weight:600; }
.why-row { display:flex; align-items:center; gap:8px; font-size:13px; color:#374151; margin-bottom:5px; }
.why-dot { width:8px; height:8px; border-radius:50%; background:#534AB7; flex-shrink:0; }
.metric-card { background:white; border:1px solid #e5e7eb; border-radius:12px; padding:16px 20px; text-align:center; }
.metric-card .val { font-size:26px; font-weight:600; color:#534AB7; }
.metric-card .lbl { font-size:13px; color:#6b7280; margin-top:4px; }
.success-banner { background:#E1F5EE; border:1px solid #A7DFC8; border-radius:10px; padding:12px 16px; color:#085041; font-size:14px; margin-bottom:16px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading VibeMatch engine…")
def load_rec():
    df = load_dataset(DATA_PATH)
    rec = VibeRecommender()
    rec.fit(df)
    return rec, df

recommender, raw_df = load_rec()

# ── helpers ──
def initials(name): return "".join(w[0] for w in str(name).split()[:2]).upper()
def score_class(s):
    if s >= 0.5: return "score-high"
    if s >= 0.35: return "score-mid"
    return "score-low"
def tags_html(values, css):
    if not isinstance(values, str) or not values.strip(): return ""
    return " ".join(f'<span class="tag {css}">{v.strip()}</span>' for v in values.split("|") if v.strip())
def bar(val, mx=5):
    pct = round(float(val)/mx*100)
    return f'<div class="progress-wrap"><div class="progress-fill" style="width:{pct}%"></div></div>'
def avatar(url, name, w=56):
    ini = initials(name)
    if isinstance(url, str) and url.startswith("http"):
        return f'<img src="{url}" style="width:{w}px;height:{w}px;border-radius:50%;object-fit:cover;border:2px solid #CECBF6;flex-shrink:0" onerror="this.style.display=\'none\'">'
    return f'<div style="width:{w}px;height:{w}px;border-radius:50%;background:#EEEDFE;color:#3C3489;display:flex;align-items:center;justify-content:center;font-size:{w//3}px;font-weight:600;flex-shrink:0">{ini}</div>'

def explain_match(t, m):
    reasons = []
    for f,l in [("interests","interests"),("music_genres","music"),("movie_categories","movies")]:
        a = set(str(t.get(f,"")).split("|")); b = set(str(m.get(f,"")).split("|"))
        sh = [x.strip() for x in a&b if x.strip()]
        if sh: reasons.append(f"Both enjoy {', '.join(sh[:3])} ({l})")
    for f,l in [("humor_style","humor"),("texting_speed","texting"),("conflict_style","conflict"),
                ("spiritual","spirituality"),("religion","religion"),("profession","profession"),
                ("state","home state"),("education_stream","education")]:
        if t.get(f) and t.get(f)==m.get(f): reasons.append(f"Same {l}: {m[f]}")
    for f,l,tol in [("social_battery","social battery",1),("spontaneity_score","spontaneity",1),("age","age",3)]:
        try:
            if abs(float(t.get(f,0))-float(m.get(f,0))) <= tol:
                reasons.append(f"Similar {l} ({t[f]} vs {m[f]})")
        except: pass
    try:
        if abs(float(t.get("annual_income_inr",0))-float(m.get("annual_income_inr",0)))/max(float(t.get("annual_income_inr",1)),1) < 0.3:
            reasons.append(f"Similar income ({format_income(t.get('annual_income_inr'))} vs {format_income(m.get('annual_income_inr'))})")
    except: pass
    return reasons[:5] if reasons else ["High overall personality similarity"]

def render_profile(p):
    st.markdown(f"""
    <div class="profile-card">
      <div style="display:flex;align-items:center;gap:16px;margin-bottom:12px">
        {avatar(p.get('profile_picture',''), p.get('name','?'), 56)}
        <div>
          <h3 style="margin:0;font-size:20px;color:#111">{p.get('name','—')}</h3>
          <p style="color:#6b7280;font-size:14px;margin:2px 0 0 0">{p.get('gender','?')} · Age {p.get('age','?')} · {p.get('city','?')}, {p.get('state','?')}</p>
          <p style="color:#9ca3af;font-size:13px;margin:2px 0 0 0">{p.get('religion','?')} · {p.get('caste_community','?')}</p>
        </div>
      </div>
      <hr class="divider">
      <div style="margin-bottom:10px">
        <div class="stat-pill"><span>Profession</span>{p.get('profession','—')}</div>
        <div class="stat-pill"><span>Education</span>{p.get('education_stream','—')}</div>
        <div class="stat-pill"><span>Income</span>{format_income(p.get('annual_income_inr',0))}</div>
        <div class="stat-pill"><span>Humor</span>{p.get('humor_style','—')}</div>
        <div class="stat-pill"><span>Texting</span>{p.get('texting_speed','—')}</div>
        <div class="stat-pill"><span>Conflict</span>{p.get('conflict_style','—')}</div>
        <div class="stat-pill"><span>Spiritual</span>{p.get('spiritual','—')}</div>
        <div class="stat-pill"><span>Height</span>{p.get('height_ft','—')} ft</div>
        <div class="stat-pill"><span>Weight</span>{p.get('weight_kg','—')} kg</div>
        <div class="stat-pill"><span>Skin</span>{p.get('skin_colour','—')}</div>
      </div>
      <div style="margin-bottom:6px">
        <span style="font-size:12px;color:#9ca3af">Social battery ({p.get('social_battery','?')}/5)</span>{bar(p.get('social_battery',0))}
        <span style="font-size:12px;color:#9ca3af">Spontaneity ({p.get('spontaneity_score','?')}/5)</span>{bar(p.get('spontaneity_score',0))}
      </div>
      <div style="margin-top:8px">
        {tags_html(p.get('interests',''),'tag-purple')}
        {tags_html(p.get('music_genres',''),'tag-teal')}
        {tags_html(p.get('movie_categories',''),'tag-amber')}
      </div>
    </div>""", unsafe_allow_html=True)

def render_match(p, rank, target):
    pct = round(p['similarity_score']*100,1)
    sc  = score_class(p['similarity_score'])
    reasons = explain_match(target, p)
    why_rows = "".join(f'<div class="why-row"><div class="why-dot"></div>{r}</div>' for r in reasons)
    st.markdown(f"""
    <div class="match-card">
      <div class="rank">#{rank}</div>
      <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px">
        {avatar(p.get('profile_picture',''), p.get('name','?'), 44)}
        <div style="flex:1">
          <h4>{p.get('name','—')}</h4>
          <p style="color:#6b7280;font-size:13px;margin:0">{p.get('age','?')} · {p.get('city','?')}, {p.get('state','?')} · {p.get('profession','?')}</p>
          <p style="color:#9ca3af;font-size:12px;margin:2px 0 0 0">{p.get('religion','?')} · {p.get('caste_community','?')} · {format_income(p.get('annual_income_inr',0))}</p>
        </div>
        <span class="score-badge {sc}">{pct}% match</span>
      </div>
      {bar(p['similarity_score'], mx=1)}
      <div style="margin-bottom:6px">{tags_html(p.get('interests',''),'tag-purple')}</div>
      <div style="font-size:13px;color:#6b7280;display:flex;gap:14px;flex-wrap:wrap;margin-bottom:10px">
        <span>😄 {p.get('humor_style','—')}</span>
        <span>💬 {p.get('texting_speed','—')}</span>
        <span>⚡ {p.get('spontaneity_score','?')}/5</span>
        <span>🔋 {p.get('social_battery','?')}/5</span>
        <span>🙏 {p.get('spiritual','—')}</span>
        <span>📚 {p.get('education_stream','—')}</span>
      </div>
      <div class="why-card">
        <h5>✨ WHY YOU MATCH</h5>{why_rows}
      </div>
    </div>""", unsafe_allow_html=True)

def score_chart(scores, matches=None):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=scores.values, nbinsx=30, marker_color="#9F99E8", opacity=0.85, name="All candidates"))
    if matches is not None and not matches.empty:
        fig.add_trace(go.Scatter(
            x=matches["similarity_score"].values, y=[5]*len(matches),
            mode="markers+text", marker=dict(color="#534AB7",size=12,symbol="diamond"),
            text=[f"#{i+1}" for i in range(len(matches))],
            textposition="top center", name="Top matches"))
    fig.update_layout(height=280, margin=dict(t=20,b=20), plot_bgcolor="white", paper_bgcolor="white",
                      legend=dict(orientation="h",y=1.1), xaxis_title="Similarity score", yaxis_title="Count")
    fig.update_xaxes(showgrid=True, gridcolor="#f3f4f6")
    fig.update_yaxes(showgrid=True, gridcolor="#f3f4f6")
    return fig

# ── Sidebar ──
with st.sidebar:
    st.markdown("## 💘 Man MilaaP")
    st.caption("Personality-based matchmaking · cosine similarity")
    st.divider()
    tab = st.radio("Navigate", ["🔍 Find by Name","✏️ New Profile","➕ Add Profile","📊 EDA Dashboard"], label_visibility="collapsed")
    st.divider()
    if tab in ["🔍 Find by Name","✏️ New Profile"]:
        st.markdown("**Match settings**")
        top_n   = st.slider("Number of matches", 1, 20, 5)
        min_sc  = st.slider("Min similarity %", 0, 80, 0, step=5)
        opp     = st.toggle("Opposite gender only", value=True)
        st.markdown("**Filters** *(optional)*")
        df_s = load_dataset(DATA_PATH)
        f_state = st.multiselect("State", sorted(df_s['state'].unique()), placeholder="Any")
        f_rel   = st.multiselect("Religion", sorted(df_s['religion'].unique()), placeholder="Any")
        f_prof  = st.multiselect("Profession", sorted(df_s['profession'].unique()), placeholder="Any")
        f_caste = st.multiselect(
            "Caste / Community",
            sorted(df_s['caste_community'].dropna().astype(str).unique()),
            placeholder="Any"
        )
        active_f = {}
        if f_state: active_f["state"] = f_state
        if f_rel:   active_f["religion"] = f_rel
        if f_prof:  active_f["profession"] = f_prof
        if f_caste: active_f["caste_community"] = f_caste
        st.divider()
    df_s2 = load_dataset(DATA_PATH)
    g2 = df_s2['gender'].value_counts()
    st.markdown(f"**Dataset:** {len(df_s2)} profiles")
    st.caption(f"👨 {g2.get('Male',0)} Male · 👩 {g2.get('Female',0)} Female")

# ══ TAB 1: Find by Name ══
if tab == "🔍 Find by Name":
    st.markdown("<h1>💘 Man MilaaP</h1>", unsafe_allow_html=True)
    df_now = load_dataset(DATA_PATH)
    c1,c2 = st.columns([2,1])
    with c1:
        profile_options = {
            f"{row['name']} (ID: {row['id']})": row['id']
            for _, row in df_now.sort_values(["name", "id"]).iterrows()
        }
        selected_profile = st.selectbox(
            "Select Profile",
            list(profile_options.keys())
        )
    with c2:
        st.markdown("<br>", unsafe_allow_html=True)
        find_btn = st.button("🔍 Find Matches", type="primary", use_container_width=True)
    if find_btn:
        with st.spinner("Calculating…"):
            uid = profile_options[selected_profile]
            target  = recommender.get_profile(uid)
            matches = recommender.recommend(uid, top_n, opp, min_sc/100, active_f or None)
        st.markdown('<div class="section-title">Target Profile</div>', unsafe_allow_html=True)
        render_profile(target)
        all_sc = recommender.engine.get_scores(uid)
        opp_g  = "Female" if target["gender"]=="Male" else "Male"
        opp_sc = all_sc[all_sc.index.isin(recommender.raw_df[recommender.raw_df["gender"]==opp_g]["id"])]
        st.markdown('<div class="section-title">Similarity Score Distribution</div>', unsafe_allow_html=True)
        st.plotly_chart(score_chart(opp_sc, matches if not matches.empty else None), use_container_width=True)
        st.caption(f"Median: **{opp_sc.median():.3f}** · Best: **{opp_sc.max():.3f}** · {len(opp_sc)} candidates")
        st.markdown(f'<div class="section-title">Top {len(matches) if not matches.empty else 0} Matches</div>', unsafe_allow_html=True)
        if matches.empty: st.warning("No matches found. Adjust filters or lower minimum similarity.")
        else:
            for rank,(_, row) in enumerate(matches.iterrows(),1): render_match(row.to_dict(), rank, target)

# ══ TAB 2: New Profile ══
elif tab == "✏️ New Profile":
    st.markdown("<h1>✏️ Find My Matches</h1>", unsafe_allow_html=True)
    st.caption("Fills your details and match instantly — not saved to dataset")
    df_now = load_dataset(DATA_PATH)
    with st.expander("👤 Personal details", expanded=True):
        c1,c2 = st.columns(2)
        with c1:
            name=st.text_input("Name","Yash Sharma"); gender=st.selectbox("Gender",["Male","Female"])
            age=st.number_input("Age",18,60,25); city=st.selectbox("City",sorted(df_now['city'].unique()))
            state=st.selectbox("State",sorted(df_now['state'].unique()))
            skin=st.selectbox("Skin colour",["Fair","Wheatish","Brown","Dark"])
            height=st.number_input("Height (ft)",4.5,7.0,5.8,step=0.1)
            weight=st.number_input("Weight (kg)",40,120,69)
            sb=st.slider("Social battery",1,5,2); sp=st.slider("Spontaneity",1,5,4)
            txting=st.selectbox("Texting speed",sorted(df_now['texting_speed'].unique()))
        with c2:
            religion=st.selectbox("Religion",sorted(df_now['religion'].unique()))
            caste=st.text_input("Caste/Community").strip().title()
            edu=st.selectbox("Education",sorted(df_now['education_stream'].unique()))
            profession=st.selectbox("Profession",sorted(df_now['profession'].unique()))
            income=st.number_input("Annual income (₹)",100000,10000000,800000,step=50000)
            humor=st.selectbox("Humor style",sorted(df_now['humor_style'].unique()))
            conflict=st.selectbox("Conflict style",sorted(df_now['conflict_style'].unique()))
            spiritual=st.selectbox("Spiritual",["Yes","No"])
               
    with st.expander("🎯 Interests & tastes", expanded=True):
        interests=st.multiselect("Interests",["Gaming","Sci-Fi","Anime","Historical","Cricket","Fitness","Cooking","Travel","Photography","Music","Reading","Dancing","Painting","Gardening","Cycling","Yoga","Movies","Fashion","Technology","Astronomy"],default=["Gaming","Anime"])
        music=st.multiselect("Music genres",["Devotional","Romantic","Soft","Pop","Rock","Hip-Hop","Classical","Jazz","EDM","Folk","Bollywood","Indie","R&B","Rap","Country"],default=["Devotional","Romantic"])
        movies=st.multiselect("Movie categories",["Action","Romance","Crime Thriller","Comedy","Horror","Sci-Fi","Drama","Documentary","Animation","Fantasy","Mystery","Historical","Biographical","Adventure","Superhero"],default=["Action","Romance"])
    if st.button("💘 Find My Matches", type="primary", use_container_width=True):
        if not interests or not music or not movies: st.warning("Select at least one interest, music genre, and movie category.")
        else:
            profile = dict(name=name,gender=gender,age=age,city=city,state=state,religion=religion,
                           caste_community=caste,education_stream=edu,profession=profession,
                           annual_income_inr=int(income),skin_colour=skin,height_ft=float(height),
                           weight_kg=int(weight),interests="|".join(interests),social_battery=sb,
                           texting_speed=txting,humor_style=humor,spontaneity_score=sp,
                           conflict_style=conflict,spiritual=spiritual,
                           music_genres="|".join(music),movie_categories="|".join(movies))
            with st.spinner("Finding your vibe matches…"):
                matches = recommender.recommend_new(profile, top_n, opp, min_sc/100, active_f or None)
            render_profile(profile)
            vec = recommender.preprocessor.transform_single(profile, recommender.preprocessor.feature_columns)
            all_sc = recommender.engine.score_new_profile(vec.values, recommender.feature_df, recommender.raw_df["id"])
            opp_g  = "Female" if gender=="Male" else "Male"
            opp_sc = all_sc[all_sc.index.isin(recommender.raw_df[recommender.raw_df["gender"]==opp_g]["id"])]
            st.markdown('<div class="section-title">Similarity Score Distribution</div>', unsafe_allow_html=True)
            st.plotly_chart(score_chart(opp_sc, matches if not matches.empty else None), use_container_width=True)
            st.caption(f"Median: **{opp_sc.median():.3f}** · Best: **{opp_sc.max():.3f}** · {len(opp_sc)} candidates")
            st.markdown(f'<div class="section-title">Top {len(matches) if not matches.empty else 0} Matches</div>', unsafe_allow_html=True)
            if matches.empty: st.warning("No matches found. Adjust filters or lower minimum similarity.")
            else:
                for rank,(_, row) in enumerate(matches.iterrows(),1): render_match(row.to_dict(), rank, profile)

# ══ TAB 3: Add Profile ══
elif tab == "➕ Add Profile":
    st.markdown("<h1>➕ Add New Profile</h1>", unsafe_allow_html=True)
    st.caption("Save a new profile to the dataset — model retrains automatically")
    df_now = load_dataset(DATA_PATH)
    with st.expander("👤 Personal details", expanded=True):
        c1,c2 = st.columns(2)
        with c1:
            name=st.text_input("Name","Yash Sharma"); gender=st.selectbox("Gender",["Male","Female"])
            age=st.number_input("Age",18,60,25); city=st.selectbox("City",sorted(df_now['city'].unique()))
            state=st.selectbox("State",sorted(df_now['state'].unique()))
            skin=st.selectbox("Skin colour",["Fair","Wheatish","Brown","Dark"])
            height=st.number_input("Height (ft)",4.5,7.0,5.8,step=0.1)
            weight=st.number_input("Weight (kg)",40,120,69)
            sb=st.slider("Social battery",1,5,2); sp=st.slider("Spontaneity",1,5,4)
            txting=st.selectbox("Texting speed",sorted(df_now['texting_speed'].unique()))
        with c2:
            religion=st.selectbox("Religion",sorted(df_now['religion'].unique()))
            caste=st.text_input("Caste/Community").strip().title()
            edu=st.selectbox("Education",sorted(df_now['education_stream'].unique()))
            profession=st.selectbox("Profession",sorted(df_now['profession'].unique()))
            income=st.number_input("Annual income (₹)",100000,10000000,800000,step=50000)
            humor=st.selectbox("Humor style",sorted(df_now['humor_style'].unique()))
            conflict=st.selectbox("Conflict style",sorted(df_now['conflict_style'].unique()))
            spiritual=st.selectbox("Spiritual",["Yes","No"])

    with st.expander("🎯 Interests & tastes", expanded=True):
        interests=st.multiselect("Interests",["Gaming","Sci-Fi","Anime","Historical","Cricket","Fitness","Cooking","Travel","Photography","Music","Reading","Dancing","Painting","Gardening","Cycling","Yoga","Movies","Fashion","Technology","Astronomy"],default=["Gaming","Anime"])
        music=st.multiselect("Music genres",["Devotional","Romantic","Soft","Pop","Rock","Hip-Hop","Classical","Jazz","EDM","Folk","Bollywood","Indie","R&B","Rap","Country"],default=["Devotional","Romantic"])
        movies=st.multiselect("Movie categories",["Action","Romance","Crime Thriller","Comedy","Horror","Sci-Fi","Drama","Documentary","Animation","Fantasy","Mystery","Historical","Biographical","Adventure","Superhero"],default=["Action","Romance"])
    st.info("📌 Profile will be saved permanently. The model will retrain with the new entry.", icon="ℹ️")
    if st.button("💾 Save Profile to Dataset", type="primary", use_container_width=True):
        required_errors = []

        if not name.strip():
            required_errors.append("Name is required")
        if not caste.strip():
            required_errors.append("Caste/Community is required")
        if not interests:
            required_errors.append("Select at least one Interest")
        if not music:
            required_errors.append("Select at least one Music Genre")
        if not movies:
            required_errors.append("Select at least one Movie Category")

        if required_errors:
            st.error("Please complete all required fields:\n\n• " + "\n• ".join(required_errors))
        else:
            seed = name.strip().replace(" ","")
            g_p  = "male" if gender=="Male" else "female"
            pic  = f"https://api.dicebear.com/9.x/avataaars/svg?seed={seed}&gender={g_p}"
            profile = dict(name=name.strip(),gender=gender,age=age,city=city,state=state,
                           religion=religion,caste_community=caste,education_stream=edu,
                           profession=profession,annual_income_inr=int(income),skin_colour=skin,
                           height_ft=float(height),weight_kg=int(weight),interests="|".join(interests),
                           social_battery=sb,texting_speed=txting,humor_style=humor,spontaneity_score=sp,
                           conflict_style=conflict,spiritual=spiritual,music_genres="|".join(music),
                           movie_categories="|".join(movies),profile_picture=pic)
            with st.spinner("Saving and retraining…"):
                new_id    = save_new_profile(profile, DATA_PATH)
                new_count = recommender.retrain(DATA_PATH)
                st.cache_resource.clear()
            st.markdown(f'<div class="success-banner">✅ <strong>{name}</strong> saved as User ID <strong>#{new_id}</strong>! Dataset now has <strong>{new_count} profiles</strong>. Model retrained.</div>', unsafe_allow_html=True)
            st.info(f"Go to '🔍 Find by Name' and select **{name}** to find matches for this profile.")

# ══ TAB 4: EDA ══
else:
    df_now = load_dataset(DATA_PATH)
    st.markdown("<h1>📊 Dataset Insights</h1>", unsafe_allow_html=True)
    st.caption(f"Exploratory analysis of {len(df_now)} profiles")
    k1,k2,k3,k4,k5 = st.columns(5)
    for col,val,lbl in [(k1,str(len(df_now)),"Total profiles"),(k2,f"{df_now['age'].mean():.0f}","Avg age"),
                         (k3,str(df_now['city'].nunique()),"Cities"),(k4,str(df_now['profession'].nunique()),"Professions"),
                         (k5,format_income(df_now['annual_income_inr'].mean()),"Avg income")]:
        col.markdown(f'<div class="metric-card"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)
    st.markdown("---")

    def chart(fig): st.plotly_chart(fig, use_container_width=True)
    GRID = "#f3f4f6"; WH = dict(plot_bgcolor="white", paper_bgcolor="white")

    r1,r2 = st.columns(2)
    with r1:
        st.markdown("#### Gender distribution")
        g=df_now['gender'].value_counts().reset_index(); g.columns=['Gender','Count']
        chart(px.pie(g,values='Count',names='Gender',color_discrete_sequence=["#534AB7","#D4537E"],hole=0.4).update_layout(height=300,margin=dict(t=10,b=10),paper_bgcolor="white"))
    with r2:
        st.markdown("#### Age distribution")
        chart(px.histogram(df_now,x='age',nbins=20,color_discrete_sequence=["#534AB7"]).update_layout(height=300,margin=dict(t=10,b=10),**WH).update_xaxes(showgrid=True,gridcolor=GRID).update_yaxes(showgrid=True,gridcolor=GRID))

    r3,r4 = st.columns(2)
    with r3:
        st.markdown("#### Top 12 professions")
        p=df_now['profession'].value_counts().head(12).reset_index(); p.columns=['Profession','Count']
        chart(px.bar(p,x='Count',y='Profession',orientation='h',color='Count',color_continuous_scale=["#EEEDFE","#534AB7"]).update_layout(height=380,margin=dict(t=10,b=10),yaxis=dict(autorange="reversed"),coloraxis_showscale=False,**WH).update_xaxes(showgrid=True,gridcolor=GRID))
    with r4:
        st.markdown("#### Income distribution (₹ Lakhs)")
        df_now['income_L']=df_now['annual_income_inr']/100000
        chart(px.histogram(df_now,x='income_L',nbins=25,color_discrete_sequence=["#1D9E75"]).update_layout(height=380,margin=dict(t=10,b=10),xaxis_title="Income (₹L)",**WH).update_xaxes(showgrid=True,gridcolor=GRID).update_yaxes(showgrid=True,gridcolor=GRID))

    r5,r6 = st.columns(2)
    with r5:
        st.markdown("#### Top 10 cities")
        c=df_now['city'].value_counts().head(10).reset_index(); c.columns=['City','Count']
        chart(px.bar(c,x='Count',y='City',orientation='h',color='Count',color_continuous_scale=["#EEEDFE","#3C3489"]).update_layout(height=340,margin=dict(t=10,b=10),yaxis=dict(autorange="reversed"),coloraxis_showscale=False,**WH).update_xaxes(showgrid=True,gridcolor=GRID))
    with r6:
        st.markdown("#### State breakdown")
        s=df_now['state'].value_counts().reset_index(); s.columns=['State','Count']
        chart(px.bar(s,x='State',y='Count',color='Count',color_continuous_scale=["#E1F5EE","#085041"]).update_layout(height=340,margin=dict(t=10,b=10),coloraxis_showscale=False,**WH).update_xaxes(tickangle=-40).update_yaxes(showgrid=True,gridcolor=GRID))

    r7,r8 = st.columns(2)
    with r7:
        st.markdown("#### Religion breakdown")
        rel=df_now['religion'].value_counts().reset_index(); rel.columns=['Religion','Count']
        chart(px.pie(rel,values='Count',names='Religion',color_discrete_sequence=px.colors.qualitative.Pastel,hole=0.35).update_layout(height=320,margin=dict(t=10,b=10),paper_bgcolor="white"))
    with r8:
        st.markdown("#### Top caste/communities")
        ca=df_now['caste_community'].value_counts().head(12).reset_index(); ca.columns=['Caste','Count']
        chart(px.bar(ca,x='Count',y='Caste',orientation='h',color='Count',color_continuous_scale=["#FAEEDA","#633806"]).update_layout(height=320,margin=dict(t=10,b=10),yaxis=dict(autorange="reversed"),coloraxis_showscale=False,**WH).update_xaxes(showgrid=True,gridcolor=GRID))

    r9,r10 = st.columns(2)
    with r9:
        st.markdown("#### Most common interests")
        ai=df_now['interests'].dropna().str.split('|').explode().str.strip().value_counts().head(12).reset_index(); ai.columns=['Interest','Count']
        chart(px.bar(ai,x='Count',y='Interest',orientation='h',color='Count',color_continuous_scale=["#EEEDFE","#3C3489"]).update_layout(height=380,margin=dict(t=10,b=10),yaxis=dict(autorange="reversed"),coloraxis_showscale=False,**WH).update_xaxes(showgrid=True,gridcolor=GRID))
    with r10:
        st.markdown("#### Humor style breakdown")
        chart(px.pie(df_now['humor_style'].value_counts().reset_index().rename(columns={'humor_style':'Humor','count':'Count'}),values='Count',names='Humor',color_discrete_sequence=px.colors.qualitative.Pastel).update_layout(height=380,margin=dict(t=10,b=10),paper_bgcolor="white"))

    r11,r12 = st.columns(2)
    with r11:
        st.markdown("#### Social battery vs Spontaneity")
        heat=df_now.groupby(['social_battery','spontaneity_score']).size().reset_index(name='count')
        pivot=heat.pivot(index='social_battery',columns='spontaneity_score',values='count').fillna(0)
        chart(px.imshow(pivot,color_continuous_scale=["#EEEDFE","#534AB7"],labels=dict(x="Spontaneity",y="Social battery",color="Count"),aspect="auto").update_layout(height=320,margin=dict(t=10,b=10),paper_bgcolor="white"))
    with r12:
        st.markdown("#### Top music genres")
        am=df_now['music_genres'].dropna().str.split('|').explode().str.strip().value_counts().head(10).reset_index(); am.columns=['Genre','Count']
        chart(px.bar(am,x='Genre',y='Count',color='Count',color_continuous_scale=["#E1F5EE","#085041"]).update_layout(height=320,margin=dict(t=10,b=10),coloraxis_showscale=False,**WH).update_xaxes(tickangle=-30).update_yaxes(showgrid=True,gridcolor=GRID))

    st.markdown("#### Income by profession (top 10)")
    tp=df_now['profession'].value_counts().head(10).index
    pb=df_now[df_now['profession'].isin(tp)].copy(); pb['income_L']=pb['annual_income_inr']/100000
    chart(px.box(pb,x='profession',y='income_L',color='profession',color_discrete_sequence=px.colors.qualitative.Pastel).update_layout(height=380,margin=dict(t=10,b=10),xaxis_title="Profession",yaxis_title="Income (₹L)",showlegend=False,**WH).update_xaxes(tickangle=-30).update_yaxes(showgrid=True,gridcolor=GRID))

    st.markdown("---")
    st.caption(f"VibeMatch EDA · {len(df_now)} profiles · {df_now['state'].nunique()} states · {df_now['profession'].nunique()} professions")

st.divider()
st.caption("VibeMatch v3 · Cosine similarity · personality + lifestyle + career features")
