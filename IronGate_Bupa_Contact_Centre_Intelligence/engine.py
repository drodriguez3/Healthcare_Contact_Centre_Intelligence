import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,brier_score_loss,accuracy_score
from sklearn.preprocessing import StandardScaler
TOPICS=['Claims status','Benefits coverage','Billing','Membership','Dental appointments','Provider directory','Policy renewal','Refunds','Digital access','Complaints','Travel cover','Address change','Payment method','Documents','Eligibility','Appointment changes','Care navigation','Authorisation status','Dependants','Cancellation','Premium query','Wellbeing services','Accessibility','Feedback','General enquiry']
FEATURES=['wait_minutes','prior_contacts','transfers','complexity','resolved']
def build(n=300000):
 r=np.random.default_rng(42); day=r.integers(0,730,n); topic=r.integers(0,25,n); wait=r.gamma(2,3,n); prior=r.poisson(1,n); transfers=r.poisson(.5,n); complexity=r.integers(1,6,n); resolved=r.binomial(1,1/(1+np.exp(- (3-.55*complexity-.35*transfers))))
 d=pd.DataFrame(dict(date=pd.Timestamp('2024-12-01')+pd.to_timedelta(day,unit='D'),customer=r.integers(1,100001,n),agent=r.integers(1,501,n),centre=r.integers(1,11,n),topic=np.array(TOPICS)[topic],wait_minutes=wait,prior_contacts=prior,transfers=transfers,complexity=complexity,resolved=resolved))
 for name,z in [('repeat',-3+.09*wait+.42*prior+.4*transfers+.25*complexity-1.1*resolved),('escalation',-4+.10*wait+.2*prior+.65*transfers+.4*complexity-.8*resolved)]: d[name]=r.binomial(1,1/(1+np.exp(-z)))
 d['satisfaction']=np.clip(np.round(4.5-.08*wait+.6*resolved-.3*transfers+r.normal(0,.6,n)),1,5)
 d['id']=np.arange(n)+1
 train=day<540; test=day>=570; metrics=[]; models={}
 for target in ['repeat','escalation']:
  m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=200)); m.fit(d.loc[train,FEATURES],d.loc[train,target]); p=m.predict_proba(d[FEATURES])[:,1]; d[target+'_risk']=p; y=d.loc[test,target]; metrics.append(dict(model=target,metric='ROC AUC',score=roc_auc_score(y,p[test]),baseline=.5)); metrics.append(dict(model=target,metric='Brier (lower better)',score=brier_score_loss(y,p[test]),baseline=brier_score_loss(y,np.full(len(y),d.loc[train,target].mean())))); models[target]=m
 # independent synthetic utterance templates; hold out phrasing, not random duplicates
 texts=[]; labels=[]; tests=[]; truth=[]
 for t in TOPICS:
  for phrase in ['I need help with {}','Please explain {}','Can you check my {}','Question regarding {}']: texts.append(phrase.format(t.lower())); labels.append(t)
  for phrase in ['Could someone assist with {} today?','Where can I get information about {}?']: tests.append(phrase.format(t.lower())); truth.append(t)
 route=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(max_iter=300)); route.fit(texts,labels); metrics.append(dict(model='routing',metric='Held-out template accuracy',score=accuracy_score(truth,route.predict(tests)),baseline=1/25))
 return d,route,pd.DataFrame(metrics)
def docs():
 return pd.DataFrame([{'id':f'KB-{i+1:03d}-{j+1}','topic':t,'text':f'Fictional training guidance — {t}. '+s} for i,t in enumerate(TOPICS) for j,s in enumerate(['Verify identity using approved procedures; record the enquiry and consult the current authorised policy before giving an answer.','Confirm the requested action, explain next steps without promising coverage, and refer unresolved requests to the relevant service team.'])])
def search(q,k=3):
 d=docs(); v=TfidfVectorizer(stop_words='english'); x=v.fit_transform(d.topic+' '+d.text); scores=(x@v.transform([q]).T).toarray().ravel(); return d.assign(score=scores).sort_values('score',ascending=False).query('score > 0').head(k)
def transcript(row):
 return f"Customer: I need help with {row.topic.lower()}.\nAgent: I will check the relevant service guidance.\nCustomer: Please explain the next steps.\nAgent: {'The administrative enquiry is resolved.' if row.resolved else 'Further staff follow-up is needed.'}"
