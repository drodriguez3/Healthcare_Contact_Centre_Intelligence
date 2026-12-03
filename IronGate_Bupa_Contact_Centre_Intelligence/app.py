import streamlit as st
import pandas as pd
from engine import build,search,transcript,TOPICS
st.set_page_config(page_title='IronGate | Contact Centre Intelligence',layout='wide')
st.markdown('**IRONGATE DATA SOLUTIONS  /  HEALTHCARE AI**')
st.title('Healthcare Contact Centre Intelligence')
st.caption('Prepared for Bupa • Independent concept demonstration • Entirely synthetic data')
st.info('Bring AI to your data. Not your data to AI. | Save time · Reduce costs · Minimise security risks')
@st.cache_resource
def load(): return build()
d,route,metrics=load()
page=st.sidebar.radio('Explore',['Executive overview','Ask your data','Ask your knowledge','Conversation intelligence','Intelligent routing','Predictive intelligence','Agent assist','Contact centre copilot','Technology & value'])
centres=st.sidebar.multiselect('Contact centres',list(range(1,11)),default=list(range(1,11)))
topics=st.sidebar.multiselect('Inquiry categories',TOPICS,default=TOPICS)
f=d[d.centre.isin(centres)&d.topic.isin(topics)]
if f.empty: st.warning('Select at least one centre and topic.'); st.stop()
def analytics(q):
 q=q.lower(); metric=next((v for k,v in [('wait','wait_minutes'),('repeat','repeat'),('escalat','escalation'),('satisf','satisfaction'),('resol','resolved')] if k in q),None)
 if metric is None and not any(k in q for k in ['volume','count','calls','interaction']): st.warning('Supported measures: volume, wait, repeat, escalation, satisfaction, resolution.'); return
 group='centre' if 'centre' in q or 'center' in q else 'topic'; g=f.groupby(group); result=g[metric].mean() if metric else g.size(); st.caption('Mean '+metric if metric else 'Interaction count'); st.bar_chart(result); st.dataframe(result.rename('value'))
def knowledge(q):
 hits=search(q)
 if hits.empty: st.warning('No matching fictional guidance found.')
 for row in hits.itertuples(): st.markdown(f'**{row.id} · {row.topic}**'); st.write(row.text)
def review():
 threshold=st.slider('Risk threshold',0.0,1.0,.35); target=st.selectbox('Review queue',['repeat_risk','escalation_risk']); queue=f[f[target]>=threshold].sort_values(target,ascending=False).head(1000); st.dataframe(queue[['id','topic','centre','resolved',target]]); st.download_button('Export review queue',queue.to_csv(index=False),'review.csv')
if page=='Executive overview':
 cols=st.columns(5)
 for c,(label,value) in zip(cols,[('Interactions',f'{len(f):,}'),('Resolution',f'{f.resolved.mean():.1%}'),('Mean wait',f'{f.wait_minutes.mean():.1f} min'),('Repeat contact',f'{f.repeat.mean():.1%}'),('Satisfaction',f'{f.satisfaction.mean():.2f}/5')]): c.metric(label,value)
 st.line_chart(f.groupby(f.date.dt.to_period('M').astype(str)).size()); st.bar_chart(f.groupby('topic').size())
elif page=='Ask your data': analytics(st.text_input('Ask a supported analytics question','Average wait by centre'))
elif page=='Ask your knowledge': knowledge(st.text_input('Search fictional guidance','claims status'))
elif page=='Conversation intelligence':
 row=f.iloc[st.number_input('Sample interaction index',0,min(len(f)-1,49999),0)]; st.code(transcript(row)); st.write('Extractive summary:',row.topic,'—','resolved' if row.resolved else 'follow-up required'); st.caption('Template-generated text; no audio or LLM.')
elif page=='Intelligent routing':
 q=st.text_area('Fictional customer inquiry','Can you check my claims status?'); p=route.predict_proba([q])[0]; i=p.argmax(); st.metric('Suggested service queue',route.classes_[i]); st.write('Model score (not calibrated):',round(float(p[i]),3)); st.warning('Human confirmation required; not clinical triage.')
elif page=='Predictive intelligence': st.dataframe(metrics); st.caption('Synthetic held-out evaluation; post-call features only.'); review()
elif page=='Agent assist': knowledge(st.selectbox('Service topic',TOPICS)); st.write('Confirm identity, check authorised policy, document next steps. Human review required.')
elif page=='Contact centre copilot':
 q=st.text_input('Operational question','Repeat calls by centre'); analytics(q); knowledge(st.selectbox('Related policy topic',TOPICS)); review()
else:
 st.markdown('### Proposed Snowflake-native implementation\n| Local demonstration | Enterprise target |\n|---|---|\n| Keyword analytics | Cortex Analyst |\n| TF-IDF retrieval | Cortex Search |\n| Template summaries | Cortex AI |\n| Scikit-learn | Snowpark ML |\n| Deterministic orchestration | Cortex Agents |\n| Streamlit | Streamlit in Snowflake |')
 calls=st.number_input('Annual interactions',min_value=0,value=1000000); mins=st.number_input('Minutes saved per interaction',min_value=0.0,value=2.0); cost=st.number_input('Loaded hourly cost (£)',min_value=0.0,value=25.0); annual=st.number_input('Annual solution cost (£)',min_value=0,value=100000); st.metric('Illustrative annual net value',f'£{calls*mins/60*cost-annual:,.0f}'); st.caption('Scenario assumptions only; not Bupa results.')
st.divider(); st.caption('No live Snowflake connection. No real customer data. Administrative support only. Not affiliated with or endorsed by Bupa.')
