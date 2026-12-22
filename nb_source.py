# %% [markdown]
# # Week 3 Project: Customer Analysis for Business Insights
# **Next Gen Software Hub Pvt. Ltd. | Data Analytics Internship**
#
# **Objective:** Apply descriptive & inferential statistics, hypothesis testing, correlation and regression to a customer dataset and convert the results into business recommendations.
#
# **Dataset:** `customer_data.csv` - 2,000 customers (demographics, channel, tenure, purchase behaviour, satisfaction, churn).
# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
import statsmodels.api as sm, statsmodels.formula.api as smf
import warnings; warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', palette='deep'); plt.rcParams.update({'figure.dpi':110,'axes.titleweight':'bold'})
pd.options.display.float_format='{:,.3f}'.format
df = pd.read_csv('customer_data.csv'); print(df.shape); df.head()
# %%
print('Missing values:', int(df.isna().sum().sum()), '| Duplicate IDs:', int(df.Customer_ID.duplicated().sum()))
df.dtypes
# %% [markdown]
# ## 1. Descriptive Statistics
# %%
num = ['Age','Annual_Income','Tenure_Months','Purchase_Frequency','Avg_Order_Value','Total_Spend','Satisfaction_Score']
desc = df[num].describe().T
desc['median']=df[num].median(); desc['IQR']=df[num].quantile(.75)-df[num].quantile(.25)
desc['skew']=df[num].skew(); desc['kurtosis']=df[num].kurt(); desc['CV_%']=desc['std']/desc['mean']*100
desc[['count','mean','median','std','min','max','IQR','skew','kurtosis','CV_%']]
# %%
print('Mode of Satisfaction_Score:', df.Satisfaction_Score.mode()[0])
print('Churn rate: %.1f%%' % (df.Churned.mean()*100))
for c in ['Gender','City_Tier','Preferred_Channel','Segment']:
    print('\n'+c); print((df[c].value_counts(normalize=True)*100).round(1).astype(str)+'%')
# %%
fig,axes=plt.subplots(2,3,figsize=(15,8))
for ax,c in zip(axes.flat,['Age','Annual_Income','Tenure_Months','Purchase_Frequency','Avg_Order_Value','Total_Spend']):
    sns.histplot(df[c],kde=True,ax=ax); ax.axvline(df[c].mean(),color='r',ls='--',label='mean'); ax.axvline(df[c].median(),color='g',ls=':',label='median'); ax.set_title(c); ax.legend()
plt.tight_layout(); plt.savefig('charts/01_distributions.png'); plt.show()
# %%
fig,axes=plt.subplots(1,3,figsize=(15,4.2))
sns.boxplot(data=df,x='Segment',y='Total_Spend',order=['Bronze','Silver','Gold'],ax=axes[0])
sns.boxplot(data=df,x='Preferred_Channel',y='Total_Spend',ax=axes[1])
sns.boxplot(data=df,x='City_Tier',y='Annual_Income',ax=axes[2])
plt.tight_layout(); plt.savefig('charts/02_boxplots.png'); plt.show()
# %%
# Outlier check using the 1.5*IQR rule
for c in ['Annual_Income','Total_Spend']:
    q1,q3=df[c].quantile([.25,.75]); i=q3-q1
    print(c,'outliers:',int(((df[c]<q1-1.5*i)|(df[c]>q3+1.5*i)).sum()))
# %% [markdown]
# ## 2. Inferential Statistics
# ### 2.1 Confidence interval for mean spend and the Central Limit Theorem
# %%
x=df.Total_Spend; m=x.mean(); se=stats.sem(x); ci=stats.t.interval(0.95,len(x)-1,loc=m,scale=se)
print(f'Mean spend = Rs {m:,.0f}; 95% CI = (Rs {ci[0]:,.0f}, Rs {ci[1]:,.0f})')
prop=df.Churned.mean(); se_p=np.sqrt(prop*(1-prop)/len(df)); print(f'Churn rate = {prop:.3%}; 95% CI = ({prop-1.96*se_p:.3%}, {prop+1.96*se_p:.3%})')
# %%
rng=np.random.default_rng(0)
means=[df.Total_Spend.sample(40,random_state=int(s)).mean() for s in rng.integers(0,1e6,2000)]
fig,ax=plt.subplots(1,2,figsize=(12,4)); sns.histplot(df.Total_Spend,ax=ax[0]); ax[0].set_title('Population (right-skewed)')
sns.histplot(means,kde=True,ax=ax[1]); ax[1].set_title('Sampling distribution of mean (n=40) ~ Normal (CLT)')
plt.tight_layout(); plt.savefig('charts/03_clt.png'); plt.show()
# %% [markdown]
# ## 3. Hypothesis Testing  (significance level alpha = 0.05)
# ### 3.1 Normality check
# %%
for c in ['Total_Spend','Annual_Income']:
    s,p=stats.shapiro(df[c].sample(500,random_state=1)); print(f'{c}: Shapiro-Wilk p={p:.4f} ->','not normal' if p<.05 else 'approximately normal')
print('\nLarge sample (n=2000) -> t-tests/ANOVA are robust by the CLT; non-parametric checks added where relevant.')
# %% [markdown]
# ### 3.2 Test 1: Do Online and In-Store customers spend differently? (Welch two-sample t-test)
# H0: mean spend (Online) = mean spend (In-Store)  |  H1: they differ
# %%
a=df[df.Preferred_Channel=='Online'].Total_Spend; b=df[df.Preferred_Channel=='In-Store'].Total_Spend
t,p=stats.ttest_ind(a,b,equal_var=False); u,pu=stats.mannwhitneyu(a,b)
d=(a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2)
print(f'Online mean={a.mean():,.0f}  In-Store mean={b.mean():,.0f}\nt={t:.3f}, p={p:.2e} | Mann-Whitney p={pu:.2e} | Cohen d={d:.2f}')
print('Decision:', 'REJECT H0 - spend differs significantly' if p<.05 else 'FAIL TO REJECT H0')
# %% [markdown]
# ### 3.3 Test 2: Does spend differ across the three channels? (One-way ANOVA + Tukey HSD)
# %%
groups=[g.Total_Spend.values for _,g in df.groupby('Preferred_Channel')]
f,p=stats.f_oneway(*groups); h,ph=stats.kruskal(*groups)
print(f'ANOVA F={f:.2f}, p={p:.2e} | Kruskal-Wallis p={ph:.2e}')
print('Decision:', 'REJECT H0 - at least one channel differs' if p<.05 else 'FAIL TO REJECT H0')
print(stats.tukey_hsd(*groups)); print('Group order:', sorted(df.Preferred_Channel.unique()))
# %% [markdown]
# ### 3.4 Test 3: Is churn associated with channel? (Chi-square test of independence)
# %%
ct=pd.crosstab(df.Preferred_Channel,df.Churned); chi,p,dof,_=stats.chi2_contingency(ct)
print(ct); print(f'chi2={chi:.3f}, dof={dof}, p={p:.4f}'); print('Decision:', 'REJECT H0 - churn depends on channel' if p<.05 else 'FAIL TO REJECT H0 - no evidence churn depends on channel')
# %% [markdown]
# ### 3.5 Test 4: Is average satisfaction different from 3.5? (One-sample t-test)
# %%
t,p=stats.ttest_1samp(df.Satisfaction_Score,3.5); print(f'mean={df.Satisfaction_Score.mean():.3f}, t={t:.3f}, p={p:.4f}')
print('Decision:', 'REJECT H0' if p<.05 else 'FAIL TO REJECT H0 - satisfaction is consistent with 3.5')
# %% [markdown]
# ### 3.6 Test 5: Do churned customers have lower satisfaction? (Welch t-test, one-sided)
# %%
c1=df[df.Churned==1].Satisfaction_Score; c0=df[df.Churned==0].Satisfaction_Score
t,p=stats.ttest_ind(c1,c0,equal_var=False,alternative='less'); print(f'Churned mean={c1.mean():.2f} vs Retained mean={c0.mean():.2f}; t={t:.2f}, p={p:.2e}')
print('Decision:', 'REJECT H0 - churned customers are less satisfied' if p<.05 else 'FAIL TO REJECT H0')
# %% [markdown]
# ## 4. Correlation Analysis
# %%
corr=df[num+['Churned']].corr(); fig,ax=plt.subplots(figsize=(8.5,6.5))
sns.heatmap(corr,annot=True,fmt='.2f',cmap='coolwarm',center=0,mask=np.triu(np.ones_like(corr,dtype=bool)),ax=ax); ax.set_title('Pearson Correlation Matrix')
plt.tight_layout(); plt.savefig('charts/04_correlation.png'); plt.show()
# %%
for x,y in [('Annual_Income','Total_Spend'),('Tenure_Months','Purchase_Frequency'),('Satisfaction_Score','Churned')]:
    r,p=stats.pearsonr(df[x],df[y]); rho,ps=stats.spearmanr(df[x],df[y]); print(f'{x:20s} vs {y:20s} Pearson r={r:+.3f} (p={p:.1e}) | Spearman rho={rho:+.3f}')
# %%
fig,axes=plt.subplots(1,2,figsize=(13,4.5))
sns.regplot(data=df.sample(600,random_state=2),x='Annual_Income',y='Total_Spend',scatter_kws={'alpha':.4,'s':18},line_kws={'color':'r'},ax=axes[0]); axes[0].set_title('Income vs Total Spend')
sns.regplot(data=df.sample(600,random_state=2),x='Tenure_Months',y='Purchase_Frequency',scatter_kws={'alpha':.4,'s':18},line_kws={'color':'r'},ax=axes[1]); axes[1].set_title('Tenure vs Purchase Frequency')
plt.tight_layout(); plt.savefig('charts/05_scatter.png'); plt.show()
# %% [markdown]
# ## 5. Regression Analysis
# ### 5.1 Simple linear regression: Total_Spend ~ Annual_Income
# %%
m1=smf.ols('Total_Spend ~ Annual_Income',data=df).fit()
print(f'Intercept={m1.params.iloc[0]:,.1f}, slope={m1.params.iloc[1]:.5f} (Rs spend per Rs 1 income), R2={m1.rsquared:.3f}, p(slope)={m1.pvalues.iloc[1]:.1e}')
# %% [markdown]
# ### 5.2 Multiple linear regression: Total_Spend ~ Income + Tenure + Frequency + Age + Channel + Tier
# %%
m2=smf.ols('Total_Spend ~ Annual_Income + Tenure_Months + Purchase_Frequency + Age + C(Preferred_Channel) + C(City_Tier)',data=df).fit(cov_type='HC3')
print(m2.summary().tables[1]); print(f'\nR2={m2.rsquared:.3f}  Adj R2={m2.rsquared_adj:.3f}  F-test p={m2.f_pvalue:.2e}  (robust HC3 standard errors)')
# %%
from statsmodels.stats.outliers_influence import variance_inflation_factor
X=sm.add_constant(df[['Annual_Income','Tenure_Months','Purchase_Frequency','Age']]); print('VIF:'); print(pd.Series([variance_inflation_factor(X.values,i) for i in range(1,X.shape[1])],index=X.columns[1:]).round(2))
fig,axes=plt.subplots(1,2,figsize=(12,4.2)); res=m2.resid
sns.scatterplot(x=m2.fittedvalues,y=res,alpha=.3,ax=axes[0]); axes[0].axhline(0,color='r'); axes[0].set(title='Residuals vs Fitted',xlabel='Fitted',ylabel='Residual')
sm.qqplot(res,line='s',ax=axes[1]); axes[1].set_title('Residual Q-Q plot')
plt.tight_layout(); plt.savefig('charts/06_regression_diagnostics.png'); plt.show()
# %% [markdown]
# ### 5.3 Logistic regression: what drives churn?
# %%
m3=smf.logit('Churned ~ Satisfaction_Score + Tenure_Months + Purchase_Frequency + Annual_Income + Age',data=df).fit(disp=0)
odds=pd.DataFrame({'coef':m3.params,'odds_ratio':np.exp(m3.params),'p_value':m3.pvalues}); print(odds.round(4)); print('Pseudo R2 =',round(m3.prsquared,3))
pred=(m3.predict(df)>0.5).astype(int); print('Accuracy @0.5 threshold =',round((pred==df.Churned).mean(),3),'(note: churn is imbalanced - baseline of predicting nobody churns =',round(1-df.Churned.mean(),3),')')
# %% [markdown]
# ## 6. Customer Segmentation Insights
# %%
seg=df.groupby('Segment').agg(Customers=('Customer_ID','count'),Avg_Spend=('Total_Spend','mean'),Avg_Income=('Annual_Income','mean'),Avg_Tenure=('Tenure_Months','mean'),Avg_Satisfaction=('Satisfaction_Score','mean'),Churn_Rate=('Churned','mean')).reindex(['Bronze','Silver','Gold'])
seg['Revenue_Share_%']=df.groupby('Segment').Total_Spend.sum().reindex(seg.index)/df.Total_Spend.sum()*100; seg
# %%
fig,axes=plt.subplots(1,2,figsize=(12,4.2))
sns.barplot(data=df,x='Satisfaction_Score',y='Churned',ax=axes[0]); axes[0].set(title='Churn Rate by Satisfaction Score',ylabel='Churn rate')
sns.barplot(data=df,x='City_Tier',y='Total_Spend',order=['Tier 1','Tier 2','Tier 3'],ax=axes[1]); axes[1].set_title('Average Spend by City Tier')
plt.tight_layout(); plt.savefig('charts/07_segments.png'); plt.show()
# %% [markdown]
# ## 7. Business Insights & Recommendations
# %%
r_inc=df.Annual_Income.corr(df.Total_Spend); gold=seg.loc['Gold']
print(f'''KEY FINDINGS
1. Customers spend on average Rs {df.Total_Spend.mean():,.0f} (95% CI Rs {ci[0]:,.0f} - Rs {ci[1]:,.0f}); churn rate is {df.Churned.mean():.1%}.
2. Income is positively correlated with spend (r = {r_inc:.2f}); each extra Rs 1 lakh income is associated with ~Rs {m1.params.iloc[1]*1e5:,.0f} more spend (simple regression).
3. Preferred channel significantly affects spend (ANOVA p<0.05): Tukey HSD shows Online and Mobile App customers spend significantly more than In-Store customers, while Online vs Mobile App is not significantly different.
4. Satisfaction is the main churn driver: odds ratio per +1 satisfaction point = {np.exp(m3.params['Satisfaction_Score']):.2f}, and churned customers score lower.
5. Gold customers ({gold.Customers:.0f}, {gold['Revenue_Share_%']:.0f}% of revenue) are the most valuable segment.

RECOMMENDATIONS
- Protect Gold/Silver revenue with loyalty rewards and priority support.
- Invest in satisfaction (service quality, delivery, resolution time): the lowest-scoring customers churn most.
- Shift marketing budget towards the channels with the highest average spend and mobile-app engagement.
- Target Tier 1 / higher-income customers with premium bundles; run onboarding programmes for low-tenure customers.
- Use the logistic model to flag at-risk customers (low satisfaction, short tenure) for proactive retention offers.''')
