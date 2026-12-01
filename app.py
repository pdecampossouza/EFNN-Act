"""Interactive educational playground. Run: streamlit run app.py."""
import numpy as np
import streamlit as st
import pandas as pd
from demo import stream,run,NAMES
from operators import KINDS

st.set_page_config(page_title='EFNN-Act | Active Learning Playground',layout='wide')
st.title('EFNN-Act — Learn only when knowledge changes')
st.markdown('[Original paper (Neurocomputing, 2022)](https://doi.org/10.1016/j.neucom.2022.09.133) · Educational reconstruction, not original experimental code.')
with st.sidebar:
    theta=st.select_slider('Specificity threshold Θ',options=[0.,1e-6,.0001,.001,.003,.008,.02,.05],value=.003)
    seed=st.number_input('Seed',min_value=0,value=42,step=1)
    alpha=st.slider('Alpha (explicit reconstruction choice)',.05,.95,.5,.05)
    method=st.selectbox('Specificity convention',['alpha','integral'])
    drift=st.selectbox('Drift',['gradual','abrupt','static'])
    neuron=st.selectbox('Neuron family',['auto',*KINDS]); budget=st.slider('Toy rule budget',4,24,16)
    geometry=st.selectbox('Unlabeled cloud statistics',['shadow','selected'])
    threshold=st.slider('Minimum displayed feature impact',0.,1.,.2,.05)
@st.cache_data(show_spinner=False)
def experiment(seed,theta,alpha,method,drift,neuron,budget,geometry):
    X,y,_=stream(seed,900,180,drift); kw=dict(neuron=neuron,method=method,geometry=geometry,alpha=alpha,budget=budget)
    m,a,sa,snap,w=run(X,y,180,theta,seed,track=True,**kw); _,f,sf,_,_=run(X,y,180,theta,seed,policy='full',**kw)
    mask=np.zeros(len(a),bool); mask[np.random.default_rng(seed+99).choice(len(a),sa['labels'],replace=False)]=True
    _,r,sr,_,_=run(X,y,180,theta,seed,policy='random',mask=mask,**kw)
    return m,a,f,r,sa,sf,sr,snap,w,X
m,a,f,r,sa,sf,sr,snap,w,X=experiment(int(seed),theta,alpha,method,drift,neuron,budget,geometry)
cols=st.columns(4); cols[0].metric('Prequential accuracy',f"{100*sa['accuracy']:.2f}%"); cols[1].metric('Requested labels',f"{sa['labels']}/{sa['samples']}"); cols[2].metric('Label reduction',f"{100*(1-sa['rate']):.1f}%"); cols[3].metric('Neuron / rules',f"{m.kind} / {m.n_rules_}")
tabs=st.tabs(['Performance','Query audit','Fuzzy rules','Rule evolution','Feature impacts','Local explanation'])
with tabs[0]:
    st.dataframe(pd.DataFrame([sa,sf,sr]),hide_index=True)
    st.line_chart(pd.DataFrame({name:pd.Series([q['correct'] for q in rows]).rolling(75,min_periods=1).mean() for name,rows in [('Active',a),('Full',f),('Random',r)]}))
    st.line_chart(pd.DataFrame({name:np.cumsum([q['queried'] for q in rows]) for name,rows in [('Active',a),('Full',f),('Random',r)]}))
    st.caption('Random reference uses an offline, label-count-matched schedule; warm-up labels are excluded from online label rates.')
with tabs[1]:
    df=pd.DataFrame(a); st.line_chart(df[['delta']].assign(Theta=theta)); st.dataframe(df[['t','rule_id','reason','birth_reason','before','after','delta','queried']]); st.download_button('Download audit CSV',df.to_csv(index=False),'query_log.csv','text/csv')
    queries=[q for q in a if q['queried'] and not q['birth']]
    if queries:
        q=st.selectbox('Specificity query',queries,format_func=lambda z:f"t={z['t']} | R{z['rule_id']:03d} | delta={z['delta']:.5f}")
        feature=st.selectbox('Feature',list(range(3)),format_func=lambda j:NAMES[j]); xx=np.linspace(0,1,200)
        st.line_chart(pd.DataFrame({'x':xx,'Before':np.exp(-.5*((xx-q['old_center'][feature])/q['old_sigma'][feature])**2),'Proposed':np.exp(-.5*((xx-q['candidate_center'][feature])/q['candidate_sigma'][feature])**2)}).set_index('x'))
with tabs[2]:
    rules=m.rules(NAMES,threshold); st.code('\n\n'.join(rules),language=None); st.download_button('Download rules','\n'.join(rules),'rules.txt','text/plain'); st.caption('Low-impact terms are hidden only in the display. Coefficients are not probabilities.')
with tabs[3]:
    st.line_chart(pd.DataFrame({'Rules':[q['n_rules'] for q in a]})); ids=sorted({i for q in snap for i in q['rules']}); rid=st.selectbox('Persistent rule ID',ids)
    history=[{'t':q['t'],**{f'Center {n}':q['rules'][rid][0][j] for j,n in enumerate(NAMES)},**{f'Class {j}':v for j,v in enumerate(q['rules'][rid][2])}} for q in snap if rid in q['rules']]; st.line_chart(pd.DataFrame(history).set_index('t'))
with tabs[4]: st.line_chart(pd.DataFrame(w,columns=NAMES))
with tabs[5]:
    x=np.array([st.slider(n,0.,1.,float(X[-1,j]),.01) for j,n in enumerate(NAMES)]); e=m.explain(x); st.write('Predicted class:',e['prediction'],'Raw scores:',e['scores']); st.bar_chart(pd.DataFrame(e['contribution'],index=[f'R{i:03d}' for i in e['rule_ids']],columns=[f'Class {j}' for j in range(m.C)])); st.write('Bias:',e['bias'])
