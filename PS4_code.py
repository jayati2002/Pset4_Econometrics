# Econometrics PS4 -- Python code for Questions 2 and 4
# Requires: numpy, pandas, statsmodels, openpyxl.  Place ccapm.xlsx and minwage.txt in the same folder.

# ===================== QUESTION 2 =====================
import numpy as np, pandas as pd
from statsmodels.sandbox.regression.gmm import GMM

d = pd.read_excel('ccapm.xlsx', header=None, names=['cratio','rrate','e'])
cr, R, e = d.cratio.values, d.rrate.values, d.e.values
endog = np.column_stack([cr[1:], R[1:]])                  # c_{t+1}/c_t, R_{t+1}
instr = np.column_stack([np.ones(len(cr)-1), cr[:-1], R[:-1], e[:-1]])  # 1, c_t/c_{t-1}, R_t, e_t

class CCAPM(GMM):
    def momcond(self, p):
        beta, gamma = p
        u = beta * self.endog[:, 0]**(-gamma) * self.endog[:, 1] - 1
        return self.instrument * u[:, None]

m = CCAPM(endog, endog, instr, k_moms=4, k_params=2)
m.data.xnames = ['beta', 'gamma']
sp = np.array([1., 1.])
opt = {'gtol': 1e-12}                                     # default tolerance stops too early

# (a) two-step GMM
ra = m.fit(start_params=sp, maxiter=2, optim_method='bfgs', optim_args=opt)
# (b) two-step GMM, Bartlett HAC weight matrix, truncation lag 5
rb = m.fit(start_params=sp, maxiter=2, weights_method='hac',
           wargs={'maxlag': 5}, optim_method='bfgs', optim_args=opt)
print(ra.params, ra.bse, ra.jtest())
print(rb.params, rb.bse, rb.jtest())
# (c) H0: beta = 0.98
print((rb.params[0] - 0.98) / rb.bse[0], rb.wald_test('beta = 0.98'))


# ===================== QUESTION 4 =====================
import numpy as np, pandas as pd, statsmodels.formula.api as smf

df = pd.read_csv('minwage.txt', sep=r'\s+', na_values='.')
df = df.dropna(subset=['wagest','empft','emppt','nmgrs',
                       'wagest2','empft2','emppt2','nmgrs2']).reset_index(drop=True)
df['fte']  = df.empft  + df.nmgrs  + 0.5*df.emppt
df['fte2'] = df.empft2 + df.nmgrs2 + 0.5*df.emppt2
df['dfte'] = df.fte2 - df.fte
df['id'] = df.index

# (a) DD table
print(df.groupby('state')[['fte','fte2']].mean())

# (b) regression DD (long format, s.e. clustered by restaurant)
L = pd.concat([df.assign(after=0, emp=df.fte), df.assign(after=1, emp=df.fte2)],
              ignore_index=True)
L['nj_after'] = L.state * L.after
cl = dict(cov_type='cluster', cov_kwds={'groups': L.id})
print(smf.ols('emp ~ state + after + nj_after', L).fit(**cl).summary())
# (c) with chain and ownership controls
print(smf.ols('emp ~ state + after + nj_after + C(chain) + own', L).fit(**cl).summary())

# (d) gap regression
df['gap'] = np.where((df.state == 1) & (df.wagest < 5.05),
                     (5.05 - df.wagest) / df.wagest, 0.0)
rg = smf.ols('dfte ~ gap', df).fit(cov_type='HC1')
mg = df.loc[df.state == 1, 'gap'].mean()
print(rg.summary(), mg, rg.params['gap'] * mg)

# (e) add state dummy and controls; test state = 0
re = smf.ols('dfte ~ gap + state + C(chain) + own', df).fit(cov_type='HC1')
print(re.summary(), re.t_test('state = 0'))
