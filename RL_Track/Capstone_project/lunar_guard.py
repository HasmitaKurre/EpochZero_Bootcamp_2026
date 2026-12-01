import argparse, json, random, os
from collections import deque
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
from torch import nn

SEEDS = (42,123,999)
DIRS = ((-1,0),(1,0),(0,-1),(0,1))
NAMES = ('Up','Down','Left','Right','Collect','Recharge','Finish')

class LunarRoverEnv(gym.Env):
    metadata = {'render_modes':['human'], 'render_fps':8}
    def __init__(self, mode='sparse', difficulty='medium', render_mode=None):
        super().__init__()
        self.mode, self.difficulty, self.render_mode = mode,difficulty,render_mode
        self.n=8; self.limit=150
        self.count,self.nc,self.nr,self.capacity = {'easy':(1,2,2,100),'medium':(3,6,5,100),'hard':(3,10,8,60)}[difficulty]
        self.action_space=spaces.Discrete(7)
        self.observation_space=spaces.Box(0,1,shape=(8,8,8),dtype=np.float32)
        self.screen=None
    def neighbors(self,p):
        for a,(dr,dc) in enumerate(DIRS):
            q=(p[0]+dr,p[1]+dc)
            if 0<=q[0]<8 and 0<=q[1]<8: yield a,q
    def distances(self, start):
        d={start:0}; queue=deque([start])
        while queue:
            p=queue.popleft()
            for _,q in self.neighbors(p):
                if q not in d and q not in self.rocks and q not in self.craters:
                    d[q]=d[p]+1; queue.append(q)
        return d
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.base=(0,0)
        for _ in range(1000):
            cells=[(i,j) for i in range(8) for j in range(8) if (i,j)!=self.base]
            cells=[cells[i] for i in self.np_random.permutation(len(cells))]
            self.craters=set(cells[:self.nc]); self.rocks=set(cells[self.nc:self.nc+self.nr]); rest=cells[self.nc+self.nr:]
            self.samples=set(rest[:self.count]); self.charger=rest[self.count]
            d=self.distances(self.base)
            if not (self.samples|{self.charger}) <= d.keys(): continue
            # Require a feasible round trip without recharge, using a nearest-target route.
            p=self.base; remaining=set(self.samples); length=0
            while remaining:
                ds=self.distances(p); q=min(remaining,key=lambda q:(ds[q],q)); length+=ds[q]+1; p=q; remaining.remove(q)
            length+=self.distances(p)[self.base]+1
            if length < self.capacity: break
        else: raise RuntimeError('Could not generate feasible map')
        self.pos=self.base; self.battery=self.capacity; self.steps=0; self.total=0.; self.used=0; self.collisions=0; self.invalid=0; self.recharges=0; self.status='exploring'; self.trail=[self.pos]; self.trace=[]
        return self.obs(),self.info()
    def obs(self):
        x=np.zeros((8,8,8),np.float32)
        for k,points in enumerate([{self.pos},{self.base},self.samples,self.craters,self.rocks,{self.charger}]):
            for p in points: x[k,p[0],p[1]]=1
        x[6].fill(self.battery/self.capacity); x[7].fill(max(0,1-self.steps/self.limit))
        return x
    def mask(self):
        m=np.zeros(7,bool)
        for a,q in self.neighbors(self.pos): m[a]=q not in self.rocks # craters deliberately remain possible
        m[4]=self.pos in self.samples; m[5]=self.pos==self.charger and self.battery<self.capacity; m[6]=self.pos==self.base and not self.samples
        return m
    def potential(self):
        targets=self.samples or {self.base}; d=self.distances(self.pos)
        return -0.8*min(d.get(q,64) for q in targets)
    def info(self):
        return {'success':self.status=='success','status':self.status,'samples':self.count-len(self.samples),'steps':self.steps,'energy':self.used,'collisions':self.collisions,'invalid':self.invalid,'recharges':self.recharges,'return':self.total,'mask':self.mask()}
    def step(self,a):
        if self.status!='exploring': raise RuntimeError('Reset after episode ends')
        if not self.action_space.contains(a): raise ValueError('Invalid action index')
        old=self.potential() if self.mode=='shaped' else 0.; self.steps+=1; r=0.; cost=1
        if a<4:
            dr,dc=DIRS[a]; q=(self.pos[0]+dr,self.pos[1]+dc)
            if not (0<=q[0]<8 and 0<=q[1]<8) or q in self.rocks: r=-1.; self.collisions+=1
            else:
                self.pos=q; self.trail.append(q)
                if q in self.craters: r=-30.; self.status='crater'
        elif a==4 and self.pos in self.samples: self.samples.remove(self.pos); r=10.
        elif a==5 and self.pos==self.charger and self.battery<self.capacity: self.battery=self.capacity; cost=0; self.recharges+=1
        elif a==6 and self.pos==self.base and not self.samples: r=50.; self.status='success'; cost=0
        else: r=-1.; self.invalid+=1
        self.battery=max(0,self.battery-cost); self.used+=cost
        if self.battery==0 and self.status=='exploring': self.status='battery'; r-=30
        terminated=self.status!='exploring'; truncated=not terminated and self.steps>=self.limit
        if truncated: self.status='timeout'
        if self.mode=='shaped': r+=0.99*(0. if terminated else self.potential())-old-0.1*cost
        self.total+=r; self.trace.append({'step':self.steps,'action':NAMES[a],'position':self.pos,'battery':self.battery,'reward':r,'remaining':len(self.samples),'status':self.status})
        if self.render_mode=='human': self.render()
        return self.obs(),float(r),terminated,truncated,self.info()
    def render(self):
        import pygame as pg
        if self.screen is None:
            pg.display.init(); pg.font.init(); self.screen=pg.display.set_mode((1000,680)); pg.display.set_caption('LunarGuard-RL'); self.font=pg.font.SysFont('sans',20); self.big=pg.font.SysFont('sans',30,bold=True)
        s=self.screen; s.fill((15,22,37))
        def text(t,x,y,color=(230,238,250),big=False): s.blit((self.big if big else self.font).render(str(t),True,color),(x,y))
        text('LUNARGUARD / LUNAR EXPLORATION',24,18,big=True)
        for i in range(8):
            for j in range(8):
                p=(i,j); x=24+j*70; y=78+i*70; c=(x+33,y+33)
                pg.draw.rect(s,(65+(i+j)%2*8,72+(i+j)%2*8,86),(x,y,66,66),border_radius=5)
                if p in self.trail: pg.draw.circle(s,(105,125,145),c,4)
                if p in self.craters: pg.draw.circle(s,(22,26,37),c,27); pg.draw.circle(s,(115,90,85),c,27,3)
                if p in self.rocks: pg.draw.polygon(s,(140,145,151),[(x+12,y+48),(x+20,y+18),(x+43,y+10),(x+55,y+48)])
                if p in self.samples: pg.draw.polygon(s,(65,225,210),[(c[0],y+9),(x+53,c[1]),(c[0],y+56),(x+13,c[1])])
                if p==self.base: pg.draw.rect(s,(85,170,240),(x+12,y+12,42,42),border_radius=5); text('B',x+26,y+20)
                if p==self.charger: pg.draw.rect(s,(220,180,65),(x+13,y+13,40,40),border_radius=5); text('+',x+27,y+19)
                if p==self.pos: pg.draw.rect(s,(245,245,250),(x+15,y+21,36,25),border_radius=6); pg.draw.circle(s,(30,40,55),(x+22,y+48),7); pg.draw.circle(s,(30,40,55),(x+44,y+48),7); pg.draw.circle(s,(65,180,250),c,7)
        text('MISSION CONTROL',610,80,big=True)
        for i,t in enumerate([f'Battery: {self.battery}/{self.capacity}',f'Samples: {self.count-len(self.samples)}/{self.count}',f'Steps: {self.steps}/{self.limit}',f'Reward: {self.total:.1f}',f'Reward mode: {self.mode}',f'Status: {self.status.upper()}']): text(t,610,140+i*38)
        pg.draw.rect(s,(50,60,75),(610,385,330,18)); pg.draw.rect(s,(65,210,145),(610,385,int(330*self.battery/self.capacity),18))
        text('B: base  +: charger  Diamond: sample',610,430); text('Dark circle: crater  Gray rock: obstacle',610,462)
        text('Arrows: move | C: collect | E: recharge',610,520); text('B: finish | R: reset | Space: pause',610,550); text('Esc: exit',610,580)
        pg.display.flip()
    def close(self):
        if self.screen is not None:
            import pygame; pygame.display.quit(); self.screen=None

class DQN(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(8,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(2048,128),nn.ReLU(),nn.Linear(128,7))
    def forward(self,x): return self.net(x)

def greedy(model,obs,mask,device):
    with torch.no_grad():
        q=model(torch.as_tensor(obs,device=device).unsqueeze(0))[0]; q=q.masked_fill(~torch.as_tensor(mask,device=device),-torch.inf); return int(q.argmax())

def heuristic(e):
    if e.mask()[6]: return 6
    if e.mask()[4]: return 4
    goals=e.samples or {e.base}; d=e.distances(e.pos); goal=min(goals,key=lambda q:(d[q],q)); back=e.distances(goal)
    return min(((back.get(q,999),a) for a,q in e.neighbors(e.pos) if q in back),key=lambda x:x)[1]

def train(mode,seed,args,device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    e=LunarRoverEnv(mode,args.difficulty); o,_=e.reset(seed=seed); model=DQN().to(device); target=DQN().to(device); target.load_state_dict(model.state_dict()); opt=torch.optim.Adam(model.parameters(),lr=3e-4); replay=deque(maxlen=30000); logs=[]
    for t in range(1,args.steps+1):
        eps=max(.05,1-.95*t/(.8*args.steps)); mask=e.mask(); a=int(random.choice(np.flatnonzero(mask))) if random.random()<eps else greedy(model,o,mask,device)
        n,r,done,trunc,info=e.step(a); replay.append((o,a,r,n,done,e.mask())); o=n
        if done or trunc:
            logs.append({'training_step':t,**{k:v for k,v in info.items() if k!='mask'}}); o,_=e.reset()
        if len(replay)>=1000 and t%4==0:
            s,a,r,n,d,m=zip(*random.sample(replay,64)); tensor=lambda x:torch.as_tensor(np.asarray(x),device=device)
            pred=model(tensor(s)).gather(1,tensor(a).long()[:,None]).squeeze(1)
            with torch.no_grad():
                nm=tensor(m); v=target(tensor(n)).masked_fill(~nm,-torch.inf).max(1).values; v=torch.where(tensor(d)|~nm.any(1),0.,v); y=tensor(r).float()+.99*v
            loss=nn.functional.smooth_l1_loss(pred,y); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),10); opt.step()
        if t%1000==0: target.load_state_dict(model.state_dict())
        if t%5000==0 or t==args.steps:
            recent=logs[-50:]; print(mode,seed,t,'success',round(np.mean([x['success'] for x in recent]),3) if recent else 0,'samples',round(np.mean([x['samples'] for x in recent]),2) if recent else 0,flush=True)
    torch.save(model.state_dict(),args.out/f'{mode}_{seed}.pt'); (args.out/f'{mode}_{seed}.json').write_text(json.dumps(logs,indent=2))

def load(args,mode,seed):
    m=DQN(); m.load_state_dict(torch.load(args.out/f'{mode}_{seed}.pt',map_location='cpu',weights_only=True)); m.eval(); return m

def evaluate(args):
    import pandas as pd
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    rows=[]; failures=[]
    for seed in SEEDS:
        for agent in ('random','heuristic','sparse','shaped'):
            model=load(args,agent,seed) if agent in ('sparse','shaped') else None; rng=np.random.default_rng(seed); e=LunarRoverEnv('sparse',args.difficulty)
            for i in range(args.episodes):
                o,_=e.reset(seed=100000+seed*1000+i)
                while True:
                    a=int(rng.choice(np.flatnonzero(e.mask()))) if agent=='random' else heuristic(e) if agent=='heuristic' else greedy(model,o,e.mask(),'cpu')
                    o,r,d,tr,info=e.step(a)
                    if d or tr: break
                rows.append({'agent':agent,'seed':seed,'episode':i,**{k:v for k,v in info.items() if k!='mask'},'sample_rate':info['samples']/e.count})
                if not info['success'] and sum(f['agent']==agent and f['seed']==seed for f in failures)<3: failures.append({'agent':agent,'seed':seed,'episode':i,'status':info['status'],'trace':e.trace})
    dest=args.out/f'eval_{args.difficulty}'; dest.mkdir(exist_ok=True); df=pd.DataFrame(rows); df.to_csv(dest/'evaluation.csv',index=False); cols=['success','sample_rate','return','energy','steps','collisions','invalid','recharges']; per=df.groupby(['agent','seed'])[cols].mean(); summary=per.groupby('agent').agg(['mean','std']); summary.to_csv(dest/'summary.csv'); print(summary.to_string()); (dest/'failures.json').write_text(json.dumps(failures,indent=2)); pd.crosstab(df.agent,df.status).to_csv(dest/'outcomes.csv')
    for metric in ['success','sample_rate','energy']:
        fig,ax=plt.subplots(); means=per.groupby('agent')[metric].mean(); std=per.groupby('agent')[metric].std(); ax.bar(means.index,means,yerr=std,capsize=4); ax.set_ylabel(metric); ax.set_title(f'{args.difficulty}: mean ± SD across seeds'); fig.tight_layout(); fig.savefig(dest/f'{metric}.png'); plt.close(fig)
    for mode in ('sparse','shaped'):
        fig,ax=plt.subplots()
        for seed in SEEDS:
            log=pd.DataFrame(json.loads((args.out/f'{mode}_{seed}.json').read_text())); ax.plot(log.training_step,log.success.rolling(50,min_periods=1).mean(),label=str(seed))
        ax.set(xlabel='Training steps',ylabel='Mission success (rolling 50 episodes)',title=mode); ax.legend(); fig.tight_layout(); fig.savefig(dest/f'learning_{mode}.png'); plt.close(fig)

def play(args):
    os.environ.setdefault('SDL_AUDIODRIVER','dummy'); os.environ.setdefault('SDL_FRAMEBUFFER_ACCELERATION','0'); import pygame as pg
    e=LunarRoverEnv(args.mode,args.difficulty,'human'); o,_=e.reset(seed=args.seed); e.render(); clock=pg.time.Clock(); model=load(args,args.mode,args.seed) if args.agent=='dqn' else None; rng=np.random.default_rng(args.seed); paused=False; running=True; finished=False
    keys={pg.K_UP:0,pg.K_DOWN:1,pg.K_LEFT:2,pg.K_RIGHT:3,pg.K_c:4,pg.K_e:5,pg.K_b:6}
    while running:
        a=None
        for event in pg.event.get():
            if event.type==pg.QUIT: running=False
            if event.type==pg.KEYDOWN:
                if event.key==pg.K_ESCAPE: running=False
                elif event.key==pg.K_r: o,_=e.reset(); finished=False; e.render()
                elif event.key==pg.K_SPACE: paused=not paused
                elif args.agent=='human': a=keys.get(event.key)
        if not running: break
        if not finished and not paused:
            if args.agent=='random': a=int(rng.choice(np.flatnonzero(e.mask())))
            elif args.agent=='heuristic': a=heuristic(e)
            elif args.agent=='dqn': a=greedy(model,o,e.mask(),'cpu')
            if a is not None: o,_,d,tr,_=e.step(a); finished=d or tr
        clock.tick(8)
    e.close()

def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['check','play','train','evaluate']); p.add_argument('--mode',choices=['sparse','shaped'],default='shaped'); p.add_argument('--difficulty',choices=['easy','medium','hard'],default='medium'); p.add_argument('--agent',choices=['human','random','heuristic','dqn'],default='human'); p.add_argument('--seed',type=int,default=42); p.add_argument('--steps',type=int,default=100000); p.add_argument('--episodes',type=int,default=100); p.add_argument('--out',type=Path,default=Path('results')); p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); args=p.parse_args(); torch.set_num_threads(2)
    if args.command=='check':
        from gymnasium.utils.env_checker import check_env
        for mode in ('sparse','shaped'): check_env(LunarRoverEnv(mode,args.difficulty),skip_render_check=True)
        e=LunarRoverEnv(difficulty=args.difficulty)
        for seed in range(20):
            e.reset(seed=seed)
            while True:
                _,_,d,tr,info=e.step(heuristic(e))
                if d or tr: break
            assert info['success'],info
        print('Environment checker and 20 heuristic missions passed.')
    elif args.command=='play': play(args)
    elif args.command=='evaluate': evaluate(args)
    else:
        args.out.mkdir(parents=True,exist_ok=True); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device); print('Device:',device,flush=True)
        (args.out/'config.json').write_text(json.dumps({'steps':args.steps,'difficulty':args.difficulty,'seeds':SEEDS,'gamma':.99},indent=2))
        for mode in ('sparse','shaped'):
            for seed in SEEDS: train(mode,seed,args,device)
if __name__=='__main__': main()
