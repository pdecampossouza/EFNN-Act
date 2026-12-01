"""Real, reproducible figures for the EFNN-Act toy experiment."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from specificity import gaussian_specificity

COLORS={'active':'#007f83','full':'#395c9b','random':'#ca8642'}

def moving(v,w=50):
    v=np.asarray(v,float); c=np.cumsum(np.r_[0.,v]); i=np.arange(1,len(v)+1); j=np.maximum(0,i-w); return (c[i]-c[j])/(i-j)

def save(fig,out,name):
    fig.tight_layout(); fig.savefig(Path(out)/name,dpi=160,bbox_inches='tight'); plt.close(fig)

def plot_all(out,m,X,y,shift,warm,a,f,r,snap,weights,summaries,theta,alpha,method):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15,'figure.facecolor':'white','axes.titleweight':'bold'})
    t=np.arange(1,len(a)+1); sh=shift[warm:]; ds=np.flatnonzero((sh>0)&(sh<1)); drift_span=(t[ds[0]],t[ds[-1]]) if len(ds) else None
    def shade(ax):
        if drift_span: ax.axvspan(*drift_span,color='0.8',alpha=.25,label='Gradual drift')
    fig,ax=plt.subplots(2,1,figsize=(10,6.6),sharex=True)
    for name,rows in [('full',f),('active',a),('random',r)]:
        ax[0].plot(t,moving([q['correct'] for q in rows],75)*100,label=name.capitalize(),color=COLORS[name],lw=1.8); ax[1].plot(t,np.cumsum([q['queried'] for q in rows]),label=name.capitalize(),color=COLORS[name],lw=1.8)
    for x in ax: shade(x); x.legend(loc='best',ncol=2)
    ax[0].set(ylabel='Rolling accuracy (%)',title='Prediction quality versus labeling effort',ylim=(0,103)); ax[1].set(xlabel='Stream sample (after warm-up)',ylabel='Cumulative oracle calls'); save(fig,out,'accuracy_and_labels.png')
    fig,ax=plt.subplots(2,1,figsize=(10,5.8),sharex=True)
    delta=np.array([np.nan if q['delta'] is None else q['delta'] for q in a]); query=np.array([q['queried'] for q in a]); birth=np.array([q['birth'] for q in a]); idx=query&~birth
    ax[0].scatter(t[~query],delta[~query],s=7,c='#b4c0c6',label='Skipped'); ax[0].scatter(t[idx],delta[idx],s=13,c='#007f83',label='Specificity query'); ax[0].axhline(theta,color='#b23c3c',ls='--',label=f'Theta = {theta:g}'); ax[0].set_yscale('symlog',linthresh=max(theta/5,1e-6)); ax[0].set(ylabel='Absolute specificity change',title='Why was a label requested?'); ax[0].legend(ncol=3,loc='best'); shade(ax[0])
    ax[1].scatter(t[birth],np.ones(birth.sum()),s=18,marker='|',c='#b23c3c',label='Novel cloud'); ax[1].scatter(t[idx],np.zeros(idx.sum()),s=15,marker='|',c='#007f83',label='Specificity change'); ax[1].set(yticks=[0,1],yticklabels=['Specificity','Novelty'],xlabel='Stream sample',ylim=(-.5,1.5)); shade(ax[1]); save(fig,out,'query_reasons.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4.2)); z=np.arange(warm,len(X)); q=np.array([a[i]['queried'] for i in range(len(a))]); ax[0].scatter(X[z,0],X[z,1],c=np.where(y[z]==0,'#395c9b','#ca8642'),s=9,alpha=.55); ax[0].set(title='All observations (evaluation labels)',xlabel='Sensor A',ylabel='Sensor B'); ax[1].scatter(X[z[~q],0],X[z[~q],1],c='#c1cbd0',s=8,alpha=.45,label='Skipped'); ax[1].scatter(X[z[q],0],X[z[q],1],c='#007f83',s=12,alpha=.75,label='Queried'); ax[1].set(title='Labels actually requested',xlabel='Sensor A',ylabel='Sensor B'); ax[1].legend(); save(fig,out,'selected_samples.png')
    fig,ax=plt.subplots(2,1,figsize=(9,5.8),sharex=True); ax[0].step(t,[q['n_rules'] for q in a],where='post',color='#007f83'); ax[0].set(title='Evolution of the knowledge base',ylabel='Active rules'); ax[1].plot(t,weights,lw=1.5); ax[1].legend(['Sensor A','Sensor B','Noise'],ncol=3); ax[1].set(xlabel='Stream sample',ylabel='LOFO relevance',ylim=(-.05,1.05)); shade(ax[0]); shade(ax[1]); save(fig,out,'knowledge_evolution.png')
    # Actual specificity query: show the feature with greatest width change.
    candidates=[q for q in a if q['queried'] and not q['birth']]
    fig,ax=plt.subplots(1,2,figsize=(10,4.2)); xx=np.linspace(0,1,300)
    if candidates:
        event=max(candidates,key=lambda q:q['delta']); j=int(np.argmax(np.abs(np.array(event['candidate_sigma'])-np.array(event['old_sigma']))/m.widths)); names=['Sensor A','Sensor B','Noise']
        for c,s,col,tag in [(event['old_center'][j],event['old_sigma'][j],'#395c9b','Before'),(event['candidate_center'][j],event['candidate_sigma'][j],'#007f83','Proposed')]:
            mu=np.exp(-.5*((xx-c)/s)**2); ax[0].plot(xx,mu,color=col,lw=2,label=f'{tag}: sigma={s:.3f}'); ax[0].fill_between(xx,0,mu,color=col,alpha=.08)
        ax[0].axhline(alpha,color='#ca8642',ls='--',label=f'alpha={alpha:g}'); ax[0].axvline(X[warm+event['t']-1,j],color='.3',ls=':',label='New sample'); ax[0].set(title=f"Actual query at t={event['t']} | R{event['rule_id']:03d}",xlabel=names[j],ylabel='Membership',ylim=(0,1.05)); ax[0].legend(fontsize=8)
        ax[1].bar(['Before','Proposed'],[event['before'],event['after']],color=['#395c9b','#007f83'],width=.55); ax[1].set(title=f"Multi-feature specificity | delta={event['delta']:.4f}",ylabel='Raw specificity'); ax[1].text(.5,.04,f"Threshold = {theta:g} | Query accepted",transform=ax[1].transAxes,ha='center',fontsize=9,bbox={'facecolor':'white','alpha':.9,'edgecolor':'none'})
    else:
        ax[0].text(.5,.5,'No non-birth specificity queries',transform=ax[0].transAxes,ha='center'); ax[0].axis('off'); s=np.linspace(0,.4,200); ax[1].plot(s,[gaussian_specificity([x],[1],alpha,method) for x in s],color='#007f83'); ax[1].set(title='Specificity decreases with width',xlabel='Gaussian sigma',ylabel='Raw specificity')
    save(fig,out,'specificity_geometry.png')
    # Persistent rule with actual consequent trajectory.
    ids=set(snap[0]['rules'])&set(snap[-1]['rules']); chosen=max(ids,key=lambda i:sum(i in q['rules'] for q in snap)) if ids else max(snap[-1]['rules'],key=lambda i:sum(i in q['rules'] for q in snap))
    items=[q for q in snap if chosen in q['rules']]; fig,ax=plt.subplots(1,2,figsize=(10,4.1)); colors=['#395c9b','#ca8642','#007f83']; qids=np.unique(np.linspace(0,len(items)-1,3,dtype=int));
    for idx,col in zip(qids,colors):
        q=items[idx]; c,s,_=q['rules'][chosen]; ax[0].plot(xx,np.exp(-.5*((xx-c[0])/s[0])**2),color=col,lw=2,label=f"t={q['t']}")
    ax[0].legend(); ax[0].set(title=f'R{chosen:03d}: Sensor A premise',xlabel='Sensor A',ylabel='Membership'); ts=[q['t'] for q in items]; v=np.stack([q['rules'][chosen][2] for q in items]); ax[1].plot(ts,v,lw=1.7); ax[1].legend([f'Class {j}' for j in range(v.shape[1])]); ax[1].set(title='Same rule: consequent evolution',xlabel='Stream sample',ylabel='Decision coefficient'); save(fig,out,'persistent_rule.png')
    ex=m.explain(X[-1]); k=ex['prediction']; contrib=ex['contribution'][:,k]; ix=np.argsort(np.abs(contrib))[-8:]; fig,ax=plt.subplots(figsize=(8,4.5)); labels=['Bias']+[f"R{ex['rule_ids'][i]:03d}" for i in ix]; vals=np.r_[ex['bias'][k],contrib[ix]]; ax.barh(labels,vals,color=np.where(vals>=0,'#007f83','#ca8642')); ax.axvline(0,color='.4'); ax.set(title=f'Local explanation: predicted class {k}',xlabel='Contribution to class score'); ax.text(.99,.02,f"Full score = {ex['scores'][k]:.3f}\nShowing bias + up to 8 largest rule contributions",transform=ax.transAxes,ha='right',va='bottom',fontsize=8,bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'}); save(fig,out,'local_explanation.png')

    # Display a real final rule and its active aggregation, not a surrogate.
    ridx=int(np.argmax(ex['activation'])); rule=m.clouds[ridx]; fig,ax=plt.subplots(1,2,figsize=(9,4.3)); names=['Sensor A','Sensor B','Noise']
    ax[0].barh(names,m.weights,color=['#007f83' if w>=.2 else '#bdc7ce' for w in m.weights]); ax[0].set(xlim=(0,1.05),xlabel='Feature impact',title=f'R{rule.id:03d} | {m.kind} aggregation'); ax[0].invert_yaxis()
    for i,w in enumerate(m.weights): ax[0].text(.02,i,f"c={rule.deployed_center[i]:.2f}, sigma={rule.deployed_sigma[i]:.2f}",va='center',fontsize=9,color='#17242b',bbox={'facecolor':'white','alpha':.84,'edgecolor':'none'})
    coeff=m.W[ridx+1]; ax[1].bar([f'Class {j}' for j in range(len(coeff))],coeff,color=['#395c9b','#ca8642'][:len(coeff)]); ax[1].axhline(0,color='.3'); ax[1].set(title='THEN | consequent scores',ylabel='Decision coefficient'); fig.suptitle('Extracted fuzzy rule (gray = hidden at impact < 0.20)',fontweight='bold'); save(fig,out,'rule_card.png')
