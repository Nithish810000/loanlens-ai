"""LoanLens AI — behavioral loan prospect intelligence hackathon MVP."""
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reflex import BankingTransactionParser, BehaviourFeatureEngineer, LoanLensDB, calculate_scores, explain_scores, generate_rm_summary
from reflex.model import load_or_train, predict

st.set_page_config(page_title="LoanLens AI",page_icon="L",layout="wide",initial_sidebar_state="expanded")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
:root{--navy:#102b47;--blue:#176b87;--gold:#c99124;--paper:#fff;--bg:#f4f7f8;--ink:#172b3a;--muted:#60717e}
.stApp{background:var(--bg);font-family:Inter,sans-serif}[data-testid="stSidebar"]{background:var(--navy)}[data-testid="stSidebar"] *{color:#edf4f7!important}
.block-container{max-width:1440px;padding-top:1.25rem;padding-bottom:3rem}h1,h2,h3{font-family:Manrope,sans-serif!important;color:var(--ink);letter-spacing:-.025em}.stAppHeader{background:rgba(244,247,248,.88);backdrop-filter:blur(12px)}
.brand{font:700 1.55rem Manrope;letter-spacing:-.03em}.brand span{color:#e5b64d}.tag{font-size:.65rem;letter-spacing:.15em;color:#9eb8c8!important}.hero{background:linear-gradient(120deg,#102b47,#174c64);color:#fff;padding:1.25rem 1.45rem;border-radius:14px;margin-bottom:1rem;box-shadow:0 9px 25px #15324a18}.hero h1{color:#fff;margin:.2rem 0}.hero p{color:#c8d9e2;margin:.2rem 0}.eyebrow{font-size:.68rem;font-weight:700;letter-spacing:.14em;color:#e5b64d}.tier{float:right;background:#fff;color:#153e55;padding:.42rem .72rem;border-radius:99px;font-size:.72rem;font-weight:800;letter-spacing:.08em}
[data-testid="stMetric"]{background:#fff;border:1px solid #dfe7ea;padding:1rem;border-radius:13px;box-shadow:0 8px 24px #173b500c;transition:transform .18s ease,box-shadow .18s ease}[data-testid="stMetric"]:hover{transform:translateY(-2px);box-shadow:0 12px 28px #173b5018}[data-testid="stMetricLabel"]{color:#657783;font-weight:600}[data-testid="stMetricValue"]{color:#173b50;font-family:Manrope}
.insight{background:#fff;border:1px solid #dfe7ea;border-radius:12px;padding:1rem;margin:.4rem 0}.positive{border-left:4px solid #268266}.caution{border-left:4px solid #c99124}.copilot{background:linear-gradient(135deg,#102b47,#174f66);color:#eaf2f5;border-radius:14px;padding:1.25rem 1.4rem;box-shadow:0 14px 32px #102b4724}.copilot b{color:#e5b64d;font-size:.72rem;letter-spacing:.1em}.score-note{font-size:.75rem;color:#6c7b85}.stButton button,.stDownloadButton button{min-height:44px;border-radius:9px;font-weight:600}.stTabs [data-baseweb="tab-list"]{gap:.25rem;background:#fff;border:1px solid #dfe7ea;padding:.3rem;border-radius:12px}.stTabs [data-baseweb="tab"]{min-height:43px;border-radius:8px;padding:.5rem .8rem}.stTabs [aria-selected="true"]{color:#fff!important;background:#176b87}.stDataFrame{border:1px solid #dfe7ea;border-radius:12px;overflow:hidden}.section-kicker{color:#176b87;font-size:.72rem;font-weight:800;letter-spacing:.12em}.workflow{background:#fff;border:1px solid #dfe7ea;border-radius:14px;padding:1.1rem}.badge{display:inline-block;border-radius:99px;padding:.35rem .7rem;background:#e7f2ef;color:#17604e;font-size:.72rem;font-weight:800}
@media(max-width:760px){.block-container{padding-left:1rem;padding-right:1rem}.tier{float:none;margin-bottom:.7rem}.hero h1{font-size:1.65rem}.stTabs [data-baseweb="tab-list"]{overflow-x:auto}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>""",unsafe_allow_html=True)

DATA=Path("data")
if not (DATA/"customer_profiles.csv").exists():
 from scripts.generate_demo_data import generate
 generate()
profiles=pd.read_csv(DATA/"customer_profiles.csv");clicks=pd.read_csv(DATA/"sample_clickstream.csv")
parser=BankingTransactionParser(); engineer=BehaviourFeatureEngineer(); db=LoanLensDB()

with st.sidebar:
 st.markdown('<div class="brand">LOAN<span>LENS</span> AI</div><div class="tag">PROSPECT INTELLIGENCE</div>',unsafe_allow_html=True);st.markdown("---")
 mode=st.radio("Assessment source",["Demo persona","Upload statement"],horizontal=False)
 if mode=="Demo persona":
  labels={r.customer_id:f"{r.name} · {r.persona}" for r in profiles.itertuples()};selected=st.selectbox("Customer persona",profiles.customer_id,format_func=lambda x:labels[x]);uploaded=None
 else:
  uploaded=st.file_uploader("CSV bank statement",type="csv",help="Supports amount or separate debit/credit columns.");selected="UPLOAD_001"
 st.markdown("---");st.caption("LOAN JOURNEY SIGNALS")
 if mode=="Demo persona":
  cs=clicks[clicks.customer_id.eq(selected)].iloc[0].to_dict()
 else: cs={"eligibility_checks":1,"return_visits":1,"dwell_minutes":5,"kyc_started":0,"documents_uploaded":0,"offer_views":1,"application_completed":0}
 cs["return_visits"]=st.slider("Return visits",0,10,int(cs["return_visits"]));cs["dwell_minutes"]=st.slider("Dwell time (minutes)",0,45,int(cs["dwell_minutes"]));cs["offer_views"]=st.slider("Offer views",0,10,int(cs["offer_views"]));cs["eligibility_checks"]=st.slider("Eligibility checks",0,10,int(cs["eligibility_checks"]));cs["kyc_started"]=int(st.checkbox("KYC started",bool(cs["kyc_started"])));cs["documents_uploaded"]=int(st.checkbox("Documents uploaded",bool(cs["documents_uploaded"])));cs["application_completed"]=int(st.checkbox("Application completed",bool(cs["application_completed"])))
 st.info("Privacy-first demo · Synthetic data · Human approval required")

if mode=="Upload statement" and uploaded is None:
 st.title("Upload a bank statement to begin");st.write("Or select Demo persona to explore five ready-made behavioral profiles.");st.stop()
try:
 txns=parser.read_csv(uploaded,selected) if uploaded else parser.read_csv(DATA/"personas"/f"{selected}.csv")
except Exception as exc: st.error(f"Could not parse statement: {exc}");st.stop()
features=engineer.transform(txns).iloc[0].to_dict();features.update({k:(int(v) if k not in {"dwell_minutes"} else float(v)) for k,v in cs.items() if k!="customer_id"})
scores=calculate_scores(features);capacity=engineer.repayment_capacity(pd.Series(features));positive,caution=explain_scores(features,scores)
profile=profiles[profiles.customer_id.eq(selected)];name="Uploaded applicant" if profile.empty else profile.name.iloc[0];persona="Custom assessment" if profile.empty else profile.persona.iloc[0]
ml=predict(load_or_train(),features);summary=generate_rm_summary(name,scores["lead_tier"],capacity,features,ml);monthly=parser.monthly_summary(txns)

st.markdown(f'<div class="hero"><span class="tier">{scores["lead_tier"].upper()}</span><div class="eyebrow">APPLICANT · {selected}</div><h1>{name}</h1><p>{persona} · {len(txns)} transactions · {features["months_observed"]} months analyzed</p></div>',unsafe_allow_html=True)
cards=st.columns(5)
for c,label,val,help_text in zip(cards,["Final priority","Repayment capacity","Repayment intention","Lead seriousness","Risk bucket"],[f'{scores["priority_score"]:.0f}/100',f'{scores["capacity_score"]:.0f}/100',f'{scores["intention_score"]:.0f}/100',f'{scores["seriousness_score"]:.0f}/100',"Low" if scores["risk_penalty"]<15 else "Medium" if scores["risk_penalty"]<30 else "High"],["Weighted decision score","Affordability and liquidity","Observed financial discipline","Clickstream purchase intent",f'Penalty: {scores["risk_penalty"]:.1f}']): c.metric(label,val,help=help_text)

with st.expander("Lead queue · compare all demo applicants",expanded=False):
 queue=[]
 for r in profiles.itertuples():
  qtx=parser.read_csv(DATA/"personas"/f"{r.customer_id}.csv");qf=engineer.transform(qtx).iloc[0].to_dict();qclick=clicks[clicks.customer_id.eq(r.customer_id)].iloc[0].drop("customer_id").to_dict();qf.update(qclick);qs=calculate_scores(qf);qcap=engineer.repayment_capacity(pd.Series(qf));queue.append({"Priority":qs["priority_score"],"Applicant":r.name,"Persona":r.persona,"Tier":qs["lead_tier"],"Capacity":qs["capacity_score"],"Intent":qs["seriousness_score"],"Safe EMI":qcap["recommended_emi"]})
 queue_df=pd.DataFrame(queue).sort_values("Priority",ascending=False)
 st.dataframe(queue_df,use_container_width=True,hide_index=True,column_config={"Priority":st.column_config.ProgressColumn(min_value=0,max_value=100,format="%.0f"),"Safe EMI":st.column_config.NumberColumn(format="₹%d")})

tabs=st.tabs(["Applicant Overview","Transaction Behaviour","Need vs Want Analysis","Repayment Capacity","Lead Seriousness","AI Explanation","RM Copilot Summary"])
with tabs[0]:
 a,b=st.columns([1.25,1])
 with a:
  st.subheader("Recommended offer")
  x,y,z,w=st.columns(4);x.metric("Monthly income",f'₹{features["monthly_income"]:,.0f}');y.metric("Monthly expenses",f'₹{features["monthly_expenses"]:,.0f}');z.metric("Safe EMI",f'₹{capacity["recommended_emi"]:,.0f}');w.metric("Approx. loan",f'₹{capacity["safe_loan_amount"]:,.0f}')
  score_data=pd.DataFrame({"Score":[scores["capacity_score"],scores["intention_score"],scores["seriousness_score"],scores["priority_score"]]},index=["Capacity","Intention","Seriousness","Final priority"])
  fig=px.bar(score_data,x="Score",y=score_data.index,orientation="h",range_x=[0,100],text_auto=".0f",color="Score",color_continuous_scale=["#bd5e4c","#c99124","#176b87"]);fig.update_layout(height=300,coloraxis_showscale=False,margin=dict(l=0,r=10,t=10,b=0),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)");st.plotly_chart(fig,use_container_width=True)
 with b:
  st.subheader("Decision evidence")
  st.markdown('<div class="insight positive"><b>What supports this decision</b><br>'+"<br>".join(f"• {x}" for x in positive)+'</div>',unsafe_allow_html=True);st.markdown('<div class="insight caution"><b>What needs attention</b><br>'+"<br>".join(f"• {x}" for x in caution)+'</div>',unsafe_allow_html=True)
 st.subheader("Relationship Manager copilot")
 st.markdown(f'<div class="copilot"><b>WHY CONTACT</b><br>{summary["why_contact"]}<br><br><b>SAFE POSITIONING</b><br>{summary["safe_offer"]}<br><br><b>RISK CHECK</b><br>{summary["risks"]}<br><br><b>CONVERSATION OPENER</b><br>{summary["conversation"]}</div>',unsafe_allow_html=True)
 st.markdown("### Offer sandbox")
 st.caption("Stress-test a proposed offer before contacting the applicant.")
 s1,s2=st.columns(2);proposed_emi=s1.slider("Proposed monthly EMI",5000,60000,int(min(max(capacity["recommended_emi"],5000),60000)),1000);shock=s2.slider("Income shock",0,40,15,5)
 stressed_income=features["monthly_income"]*(1-shock/100);buffer=stressed_income-features["monthly_expense"]-proposed_emi;coverage=max(stressed_income/(features["monthly_expense"]+proposed_emi+1),0);o1,o2,o3=st.columns(3);o1.metric("Post-EMI buffer",f"₹{buffer:,.0f}");o2.metric("Coverage ratio",f"{coverage:.2f}×");o3.metric("Scenario", "PASS" if buffer>0 and coverage>1.1 else "REVIEW")
 st.progress(min(max(coverage/2,0),1),text="Cash-flow coverage under selected shock")
 if st.button("Save assessment to LoanLens",type="primary",use_container_width=True): db.save(selected,txns,scores,capacity,features);st.success("Assessment saved to SQLite audit trail.")
with tabs[1]:
 c1,c2=st.columns(2)
 with c1:
  st.subheader("Monthly cash flow");m=monthly.melt(id_vars="month",value_vars=["income","spend","investment","emi"],var_name="Flow",value_name="Amount");st.plotly_chart(px.bar(m,x="month",y="Amount",color="Flow",barmode="group",color_discrete_map={"income":"#176b87","spend":"#c99124","investment":"#27806b","emi":"#b85d4c"}),use_container_width=True)
 with c2:
  st.subheader("Transaction category mix");mix=txns[txns.direction.eq("debit")].groupby("merchant_category",as_index=False).amount.sum().sort_values("amount");st.plotly_chart(px.bar(mix,x="amount",y="merchant_category",orientation="h",color="amount",color_continuous_scale=["#dce8ec","#176b87"]),use_container_width=True)
 metrics=pd.DataFrame({"Metric":["Savings ratio","EMI burden","Want-spend ratio","Need-spend ratio","Investment ratio","Spending discipline","Salary regularity","Minimum balance","Average balance","Low-balance days / month"],"Value":[f'{features["savings_ratio"]:.1%}',f'{features["emi_burden"]:.1%}',f'{features["want_spend_ratio"]:.1%}',f'{features["need_spend_ratio"]:.1%}',f'{features["investment_ratio"]:.1%}',f'{features["spending_discipline"]:.1%}',f'{features["salary_regularity"]:.1%}',f'₹{features["min_balance"]:,.0f}',f'₹{features["avg_balance"]:,.0f}',f'{features["low_balance_days"]:.1f}']});st.dataframe(metrics,use_container_width=True,hide_index=True)
 st.subheader("Balance trend");st.line_chart(txns.set_index("date")["balance"],height=240)
 st.dataframe(txns,use_container_width=True,hide_index=True)
with tabs[2]:
 st.subheader("Need vs Want analysis");classes=txns[txns.direction.eq("debit")].groupby("expense_class",as_index=False).amount.sum();st.plotly_chart(px.pie(classes,values="amount",names="expense_class",hole=.52,color_discrete_map={"Need":"#176b87","Want":"#c99124","Investment":"#27806b","Risk":"#b85d4c"}),use_container_width=True);a,b,c=st.columns(3);a.metric("Need spend",f'{features["need_spend_ratio"]:.1%}');b.metric("Want spend",f'{features["want_spend_ratio"]:.1%}');c.metric("Investment",f'{features["investment_ratio"]:.1%}')
with tabs[3]:
 st.subheader("Repayment capacity");a,b,c,d=st.columns(4);a.metric("Capacity score",f'{scores["capacity_score"]:.0f}/100');b.metric("Disposable income",f'₹{features["disposable_income"]:,.0f}');c.metric("EMI burden",f'{features["emi_burden"]:.1%}');d.metric("Safe EMI",f'₹{capacity["recommended_emi"]:,.0f}');st.progress(scores["capacity_score"]/100,text="Income stability + disposable income + low EMI burden + balance strength");st.subheader("EMI burden");st.bar_chart(pd.DataFrame({"Share":[features["emi_burden"],max(1-features["emi_burden"],0)]},index=["Existing EMI","Remaining income share"]))
with tabs[4]:
 st.subheader("Lead seriousness funnel");funnel=pd.DataFrame({"Stage":["Loan page","EMI calculator","Repeat visit","KYC started","Documents uploaded","Application completed"],"Signal":[min(cs.get("loan_page_time",cs.get("dwell_minutes",0))*4,100),cs.get("emi_calculator_used",0)*100,min(cs["return_visits"]*20,100),cs["kyc_started"]*100,cs["documents_uploaded"]*100,cs["application_completed"]*100]});st.plotly_chart(px.funnel(funnel,x="Signal",y="Stage",color_discrete_sequence=["#176b87"]),use_container_width=True);st.metric("Lead Seriousness Score",f'{scores["seriousness_score"]:.0f}/100')
with tabs[5]:
 st.subheader("AI explanation & feature importance");st.caption("Random Forest local probability deltas against a neutral applicant baseline. The transparent scorecard remains the final decision layer.");contrib=pd.DataFrame({"Feature":ml["contributions"].keys(),"Impact":ml["contributions"].values()}).head(12).sort_values("Impact");fig=px.bar(contrib,x="Impact",y="Feature",orientation="h",color="Impact",color_continuous_scale=["#b85d4c","#f5f5f0","#176b87"],color_continuous_midpoint=0,text_auto=".3f");fig.update_layout(coloraxis_showscale=False,height=470);st.plotly_chart(fig,use_container_width=True);st.caption(f'ML corroboration: {ml["label"]} at {ml["confidence"]:.0%} confidence. Synthetic model; validate before production.')
with tabs[6]:
 st.subheader("Relationship Manager summary");st.markdown(f'<div class="copilot"><b>WHY CONTACT</b><br>{summary["why_contact"]}<br><br><b>SAFE POSITIONING</b><br>{summary["safe_offer"]}<br><br><b>RISK CHECK</b><br>{summary["risks"]}<br><br><b>CONVERSATION OPENER</b><br>{summary["conversation"]}</div>',unsafe_allow_html=True)
 if selected=="CUST_1001": st.success('“This is the customer the RM should call first.”')
 elif selected=="CUST_1002": st.warning('“Traditional income check may approve him, but behaviour shows repayment stress.”')
 elif selected=="CUST_1005": st.info('“This prevents wasting RM time.”')
 st.markdown("### RM action workspace")
 a1,a2=st.columns(2);disposition=a1.selectbox("Disposition",["Contact today","Schedule follow-up","Request documents","Hold for review","Do not pursue"]);channel=a2.selectbox("Preferred channel",["Phone call","WhatsApp","Email","Branch appointment"]);note=st.text_area("Internal note",placeholder="Add a concise handoff note for the relationship manager…")
 report=f"""# LoanLens AI — Applicant Assessment\n\n**Applicant:** {name} ({selected})  \n**Lead tier:** {scores['lead_tier']}  \n**Final priority:** {scores['priority_score']:.0f}/100  \n**Capacity / Intention / Seriousness:** {scores['capacity_score']:.0f} / {scores['intention_score']:.0f} / {scores['seriousness_score']:.0f}  \n**Safe EMI:** ₹{capacity['recommended_emi']:,.0f}  \n**Approximate loan:** ₹{capacity['safe_loan_amount']:,.0f}\n\n## Recommendation\n{summary['why_contact']}\n\n{summary['safe_offer']}\n\n## Risks\n{summary['risks']}\n\n## RM next step\n{disposition} via {channel}. {note}\n\n*Decision support only. Final approval requires human review.*\n"""
 b1,b2=st.columns(2);b1.download_button("Download assessment brief",report,f"LoanLens_{selected}_assessment.md","text/markdown",use_container_width=True);b2.download_button("Export normalized transactions",txns.to_csv(index=False),f"LoanLens_{selected}_transactions.csv","text/csv",use_container_width=True)
 st.subheader("SQLite audit trail");recent=db.recent();st.dataframe(recent,use_container_width=True,hide_index=True) if not recent.empty else st.info("Save the assessment from Applicant Overview to create an audit record.")
