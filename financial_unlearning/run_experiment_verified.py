"""Verified, reduced-runtime WTI volatility-regime MBU experiment.
Uses the supplied data_prep.py, np_mlp.py and quantify.py implementations.
MIA non-members are drawn from the chronological validation set (not distant test years).
Oracle forget-set MIA is intentionally undefined because the oracle never trained on forget samples.
"""
import os, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, f1_score, balanced_accuracy_score
from data_prep import build_dataset
from np_mlp import train_model, mbu_unlearn
import quantify as Q

CSV='/mnt/data/WTI_Historical_Data.csv.csv'
OUT='/mnt/data/wti_mbu_verified_outputs'
os.makedirs(OUT, exist_ok=True)
SEEDS=[42,43,44]
FORGET=2
RETAIN=(0,1)
TRAIN_HP=dict(epochs=150,batch=128,lr=1e-3,wd=1e-2,patience=12,dropout=0.1)
MBU_BATCH=64
LAM_F=LAM_R=1.0
RETAIN_DROP_TOL=0.02
GRID=[(lr,10,lm) for lr in (5e-5,2e-4) for lm in (0.5,2.0)]

D=build_dataset(CSV)
Xtr,ytr,Xva,yva,Xte,yte=[D[k] for k in ('X_train','y_train','X_val','y_val','X_test','y_test')]
fm=ytr==FORGET; rm=np.isin(ytr,RETAIN)
Xf,yf,Xr,yr=Xtr[fm],ytr[fm],Xtr[rm],ytr[rm]
va_f=yva==FORGET; va_r=np.isin(yva,RETAIN)
te_f=yte==FORGET; te_r=np.isin(yte,RETAIN)
SPLITS={
 'train_forget':(Xf,yf),'train_retain':(Xr,yr),
 'val_forget':(Xva[va_f],yva[va_f]),'val_retain':(Xva[va_r],yva[va_r]),
 'test_forget':(Xte[te_f],yte[te_f]),'test_retain':(Xte[te_r],yte[te_r]),'test_all':(Xte,yte)
}
models_by_seed={}; timing={}; history={}
print('DATA',json.dumps(D['info'],indent=2),flush=True)
print('FEATURES',D['features'],'THRESHOLDS',D['thresholds'],flush=True)

# Train Original and Oracle models.
for seed in SEEDS:
    orig,h,t=train_model(Xtr,ytr,Xva,yva,seed,**TRAIN_HP)
    oracle,ho,to=train_model(Xr,yr,Xva[va_r],yva[va_r],seed,**TRAIN_HP)
    models_by_seed[seed]={'original':orig,'oracle':oracle}
    timing[(seed,'original')]=t; timing[(seed,'oracle')]=to
    history[f'original_{seed}']=h; history[f'oracle_{seed}']=ho
    print(f'SEED {seed}: original={t:.2f}s ({h["epochs_run"]} ep), oracle={to:.2f}s ({ho["epochs_run"]} ep)',flush=True)

# Validation-only hyperparameter selection. Store candidate models to avoid rerunning.
grid_rows=[]; candidate_models={}
for lr,epochs,lam_m in GRID:
    cfg=(lr,epochs,lam_m)
    for seed in SEEDS:
        m,h,t=mbu_unlearn(models_by_seed[seed]['original'],Xf,yf,Xr,yr,
            lr=lr,epochs=epochs,lam_f=LAM_F,lam_r=LAM_R,lam_m=lam_m,
            batch=MBU_BATCH,seed=seed)
        candidate_models[(cfg,seed)]=m
        vf_acc=Q.accuracy_loss(m.predict_logp(SPLITS['val_forget'][0]),SPLITS['val_forget'][1])[0]
        vr_acc=Q.accuracy_loss(m.predict_logp(SPLITS['val_retain'][0]),SPLITS['val_retain'][1])[0]
        orig_vr=Q.accuracy_loss(models_by_seed[seed]['original'].predict_logp(SPLITS['val_retain'][0]),SPLITS['val_retain'][1])[0]
        grid_rows.append({'lr':lr,'epochs':epochs,'lam_m':lam_m,'seed':seed,'val_forget_accuracy':vf_acc,
                          'val_retain_accuracy':vr_acc,'original_val_retain_accuracy':orig_vr,'mbu_seconds':t})
        print(f'GRID lr={lr:g} epochs={epochs} lam_m={lam_m:g} seed={seed}: forget={vf_acc:.3f}, retain={vr_acc:.3f}',flush=True)
G=pd.DataFrame(grid_rows)
Gm=G.groupby(['lr','epochs','lam_m'],as_index=False).mean(numeric_only=True)
Gm['feasible']=Gm.val_retain_accuracy >= Gm.original_val_retain_accuracy-RETAIN_DROP_TOL
pool=Gm[Gm.feasible] if Gm.feasible.any() else Gm
pool=pool.sort_values(['val_forget_accuracy','val_retain_accuracy'],ascending=[True,False])
selrow=pool.iloc[0]
SEL={'lr':float(selrow.lr),'epochs':int(selrow.epochs),'lam_m':float(selrow.lam_m)}
selcfg=(SEL['lr'],SEL['epochs'],SEL['lam_m'])
print('SELECTED VALIDATION CONFIG',SEL,'feasible',int(Gm.feasible.sum()),'of',len(Gm),flush=True)
G.to_csv(f'{OUT}/hp_grid_validation_per_seed.csv',index=False)
Gm.to_csv(f'{OUT}/hp_grid_validation_mean.csv',index=False)

# Evaluate chosen models on the untouched test set.
rows=[]; prediction_rows=[]
for seed in SEEDS:
    models={**models_by_seed[seed],'mbu':candidate_models[(selcfg,seed)]}
    for name,m in models.items():
        for split,(X,y) in SPLITS.items():
            lp=m.predict_logp(X)
            acc,loss=Q.accuracy_loss(lp,y)
            rows += [{'seed':seed,'model':name,'metric':'accuracy','split':split,'value':acc},
                     {'seed':seed,'model':name,'metric':'nll','split':split,'value':loss}]
        # Distribution comparison to oracle on fixed sets, using supplied histogram-KL-style metric.
        if name!='oracle':
            for split in ('train_forget','train_retain','test_forget','test_retain','test_all'):
                X,y=SPLITS[split]
                dist=Q.klom(models['oracle'].predict_logp(X),m.predict_logp(X),y)
                rows.append({'seed':seed,'model':name,'metric':'KLoM_style_KL_oracle_to_model','split':split,'value':dist})
        # Forget MIA: original/MBU have seen forget training samples; oracle has not, so N/A.
        if name!='oracle':
            mf,sdf,firstn=Q.mia_forget(m.predict_logp(Xf),yf,m.predict_logp(Xva),yva,FORGET,seed=seed)
            adv,advstd=Q.mia_attack_advantage(m.predict_logp(Xf),yf,m.predict_logp(Xva[va_f]),yva[va_f],seed=seed)
            rows.append({'seed':seed,'model':name,'metric':'MIA_AUC_forget','split':'train_forget_vs_validation_forget','value':mf})
            rows.append({'seed':seed,'model':name,'metric':'MIA_attack_advantage_forget','split':'train_forget_vs_validation_forget','value':adv})
            rows.append({'seed':seed,'model':name,'metric':'MIA_AUC_forget_draw_std','split':'train_forget_vs_validation_forget','value':sdf})
        # Retain MIA: retain observations are training members for all three models.
        mr,sdr=Q.mia_retain(m.predict_logp(Xr),yr,m.predict_logp(Xva),yva,RETAIN,seed=seed)
        advr,advrs=Q.mia_retain_attack_advantage(m.predict_logp(Xr),yr,m.predict_logp(Xva),yva,RETAIN,seed=seed)
        rows.append({'seed':seed,'model':name,'metric':'MIA_AUC_retain','split':'train_retain_vs_validation_retain','value':mr})
        rows.append({'seed':seed,'model':name,'metric':'MIA_attack_advantage_retain','split':'train_retain_vs_validation_retain','value':advr})
        rows.append({'seed':seed,'model':name,'metric':'MIA_AUC_retain_draw_std','split':'train_retain_vs_validation_retain','value':sdr})
        # Per-class test diagnostics.
        p=m.predict_logp(Xte).argmax(1)
        rows.append({'seed':seed,'model':name,'metric':'test_balanced_accuracy','split':'test_all','value':balanced_accuracy_score(yte,p)})
        rows.append({'seed':seed,'model':name,'metric':'test_macro_f1','split':'test_all','value':f1_score(yte,p,average='macro')})
        rows.append({'seed':seed,'model':name,'metric':'test_high_volatility_recall','split':'test_all','value':float(((p==2)&(yte==2)).sum()/max(1,(yte==2).sum()))})
        if seed==SEEDS[0]:
            pd.DataFrame(classification_report(yte,p,labels=[0,1,2],target_names=['Low','Medium','High'],output_dict=True)).T.to_csv(f'{OUT}/classification_report_{name}.csv')
            pd.DataFrame(confusion_matrix(yte,p,labels=[0,1,2]),index=['actual_low','actual_medium','actual_high'],columns=['pred_low','pred_medium','pred_high']).to_csv(f'{OUT}/confusion_matrix_{name}.csv')
        t=timing[(seed,'original')] if name=='original' else timing[(seed,'oracle')] if name=='oracle' else float(G[(G.lr==SEL['lr'])&(G.epochs==SEL['epochs'])&(G.lam_m==SEL['lam_m'])&(G.seed==seed)].mbu_seconds.iloc[0])
        rows.append({'seed':seed,'model':name,'metric':'training_or_unlearning_time_seconds','split':'all','value':t})
        if name=='mbu': rows.append({'seed':seed,'model':name,'metric':'original_plus_mbu_time_seconds','split':'all','value':timing[(seed,'original')]+t})
    print('EVALUATED SEED',seed,flush=True)

R=pd.DataFrame(rows)
R.to_csv(f'{OUT}/results_all_long.csv',index=False)
S=R.groupby(['model','metric','split'])['value'].agg(['mean','std','min','max','count']).reset_index()
S.to_csv(f'{OUT}/results_summary.csv',index=False)

# Figures: show means across seeds, with standard-deviation error bars.
def barplot(metric,split,title,ylabel,filename,models=('original','oracle','mbu')):
    sub=S[(S.metric==metric)&(S.split==split)].set_index('model').reindex(models)
    if sub['mean'].notna().any():
        fig,ax=plt.subplots(figsize=(7,4.5)); x=np.arange(len(models))
        ax.bar(x,sub['mean'].values,yerr=sub['std'].fillna(0).values,capsize=4)
        ax.set_xticks(x,models); ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.25)
        fig.tight_layout(); fig.savefig(f'{OUT}/{filename}',dpi=180); plt.close(fig)
barplot('accuracy','test_forget','Test accuracy on forgotten high-volatility class','Accuracy','forget_accuracy.png')
barplot('accuracy','test_retain','Test accuracy on retained low/medium classes','Accuracy','retain_accuracy.png')
barplot('KLoM_style_KL_oracle_to_model','test_all','Histogram margin KL: Oracle || Model','KL divergence (lower = closer)','klom_style.png',models=('original','mbu'))
barplot('MIA_AUC_forget','train_forget_vs_validation_forget','Forget-set membership inference AUC','ROC AUC','mia_forget.png',models=('original','mbu'))
barplot('training_or_unlearning_time_seconds','all','Training / unlearning time','Seconds','runtime.png')

meta={'seeds':SEEDS,'forget_class':2,'retain_classes':[0,1],'class_names':['Low','Medium','High'],
      'architecture':'8 -> 64 ReLU -> 32 ReLU -> 3; dropout 0.1','training_hyperparameters':TRAIN_HP,
      'mbu':{'batch':MBU_BATCH,'lambda_forget':LAM_F,'lambda_retain':LAM_R,'gradient_clip':1.0,'weight_decay':0.0,
             'selected_validation_hyperparameters':SEL,'grid':GRID,'retain_drop_tolerance':RETAIN_DROP_TOL},
      'data':D['info'],'features':D['features'],'future_rv_thresholds':D['thresholds'],
      'notes':['NumPy implementation because PyTorch was unavailable in original environment.',
               'Oracle forget-set MIA is undefined: oracle never trained on forget samples.',
               'MIA non-members are drawn from validation period; chronological distribution shift remains a limitation. Both raw AUC and direction-invariant attack advantage max(AUC,1-AUC) are reported.',
               'KLoM_style is custom histogram KL of prediction margins, not canonical per-example KLoM.',
               'High-volatility class forgetting is a controlled research intervention, not a recommended risk-management action.']}
with open(f'{OUT}/experiment_config.json','w') as f: json.dump(meta,f,indent=2)
with open(f'{OUT}/unlearning_histories.json','w') as f: json.dump(history,f,indent=2)
print('\nSUMMARY\n',S.round(4).to_string(index=False),flush=True)
print('\nOUTPUT_DIR',OUT,flush=True)
