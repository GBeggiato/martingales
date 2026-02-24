from dataclasses import dataclass
import typing as ty

import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray


BATCH_SIZE = 1<<10
MC_CONFIDENCE = 3


type MCResults = tuple[ndarray, ndarray]


class Martingale(ty.Protocol):
    """ generic abstraction for the usual steps of a MC simulation """

    def alloc(self) -> MCResults:
        """where to allocate the sum of results and sum of squared results"""
        ...

    def simulate(self, reps: int, rand: np.random.RandomState) -> ndarray:
        """ this should return a single batch of simulations """
        ...


def _mc_alloc(times: int) -> MCResults:
    """default allocations for a MC result"""
    a = np.zeros(shape=times+1, dtype=np.double)
    b = np.zeros(shape=times+1, dtype=np.double)
    return a, b


def _mc_stats(s: ndarray, ss: ndarray, reps: int) -> MCResults:
    """
    from sum of results and sum of squared results (2nd moment), compute the
    MC value and confidence interval
    """
    s /= reps
    ss = MC_CONFIDENCE * np.sqrt((ss/reps - s*s)/reps)
    return s, ss


def montecarlo(m: Martingale, reps: int, rand: np.random.RandomState):
    """full simulation of a generic martingale"""
    reps = max(reps, BATCH_SIZE)
    print("%16d"%reps)
    sums, second_moment = m.alloc()
    flag = 0
    while flag != reps:
        x = m.simulate(BATCH_SIZE, rand)
        sums += np.sum(x, axis=1)
        second_moment += np.sum(x*x, axis=1)
        flag += BATCH_SIZE
        if flag%(1<<20)==0:
            print("%16d\r"%flag, end="", flush=True)
    print("\n")
    return _mc_stats(sums, second_moment, reps)


def plot_mc(res: MCResults, dt: float, constant: bool = True):
    """simple MC plotting routine"""
    mean, err = res
    s0 = mean[0]
    ax = [dt*i for i in range(len(mean))]
    plt.errorbar(x=ax, y=mean, yerr=err)
    if constant:
        plt.ylim(s0*.95, s0*1.05)
        plt.plot([0, ax[-1]], [s0, s0], "r")
    plt.show()

# ====================================================================


























@dataclass(frozen=True, slots=True)
class GeometricBrownianMotion(Martingale):
    steps: int
    mu: float
    sigma: float
    dt: float
    s0: float

    def alloc(self) -> MCResults:
        return _mc_alloc(self.steps)

    def simulate(self, reps: int, rand: np.random.RandomState) -> ndarray:
        """returns N GMB trajs, as a matrix"""
        x = np.empty(shape=(self.steps+1, reps)) 
        shocks = rand.normal(
            size=(self.steps, reps),
            scale=np.sqrt(self.dt)*self.sigma
        )
        x[1:] = (self.mu-.5*self.sigma*self.sigma)*self.dt + shocks
        np.add.accumulate(x[1:], out=x[1:], axis=0)
        np.exp(x[1:], out=x[1:])
        x[0] = self.s0
        np.multiply(x[1:], self.s0, out=x[1:])
        return x

# ====================================================================

@dataclass(frozen=True, slots=True)
class GCIR(Martingale):
    periods: int
    v0: float
    k: float
    theta: float
    dt: float
    eta: float

    def alloc(self) -> MCResults:
        return _mc_alloc(self.periods)

    def simulate(self, reps: int, rand: np.random.RandomState) -> ndarray:
        V = np.empty(shape=(self.periods+1, reps))
        V[0] = self.v0
        G = rand.normal(size=(self.periods, reps)) 
        for i in range(self.periods):
            v = V[i]
            g = G[i]
            V[i+1] = v + self.k*(self.theta - v)*self.dt + self.eta*np.sqrt(v*self.dt)*g
            V[i+1] = np.maximum(V[i+1], 0.0)
        return V

# ====================================================================

@dataclass(frozen=True, slots=True)
class HullWhite(Martingale):
    times: int
    r0: float
    a: float
    dt: float
    sigma: float
    gcir: GCIR

    def alloc(self) -> MCResults:
        return _mc_alloc(self.times)

    def simulate(self, reps: int, rand: np.random.RandomState) -> ndarray:
        """
        1 factor Hull-White model W, th and a are matrix of shape (times, reps)
        """
        r = np.empty(shape=(self.times+1, reps))
        th = self.gcir.simulate(reps, rand)
        g = rand.normal(size=(self.times, reps)) 
        w = g * self.sigma*np.sqrt(self.dt)
        r[0] = self.r0
        for t in range(self.times):
            r[t+1] = r[t] + (th[t] - self.a*r[t])*self.dt + w[t]
        return r

# ====================================================================

@dataclass(frozen=True, slots=True)
class BrownianBridge(Martingale):
    steps: int
    dt: float
    a: float
    b: float

    def alloc(self) -> MCResults:
        return _mc_alloc(self.steps)

    def simulate(self, reps: int, rand: np.random.RandomState) -> ndarray:
        """mc over a browinian bridge"""
        ax = np.arange(self.steps+1)*self.dt
        x = np.empty(shape=(self.steps+1, reps))
        x[0] = 0
        x[1:] = rand.normal(scale=np.sqrt(self.dt), size=(self.steps, reps))
        np.add.accumulate(x[1:], out=x[1:], axis=0)
        last = x[-1]
        for i in range(self.steps+1):
            x[i] -= ax[i]*last
        if self.a==self.b and self.a==0:
            return x
        if self.a==self.b and self.a!=0:
            return x+self.a
        if self.a != 0:
            for i in range(self.steps+1):
                x[i] += (1-ax[i])*self.a
        if self.b !=0 :
            for i in range(self.steps+1):
                x[i] += ax[i]*self.b
        return x

# ====================================================================

@dataclass(frozen=True, slots=True)
class BrownianExcursion(Martingale):
    steps: int
    dt: float
    a: float
    b: float

    def alloc(self) -> MCResults:
        return _mc_alloc(self.steps)

    def simulate(self, reps: int, rand: np.random.RandomState) -> ndarray:
        """generates some brownian excursion processes"""
        be = np.empty(shape=(self.steps+1, reps))
        i = 0
        bridge = BrownianBridge(self.steps, self.dt, 0.0, 0.0)
        while i!=reps:
            bb = bridge.simulate(reps, rand)
            for j in range(reps):
                z = bb[:, j]
                if z.min() >= 0:
                    be[:, i] = z
                    i += 1
                elif z.max() <= 0:
                    be[:, i] = -z
                    i += 1
                if i==reps:
                    break
        return be

# ====================================================================

@dataclass(frozen=True, slots=True)
class Heston(Martingale):
    periods: int
    dt: float
    v0: float
    k: float
    theta: float
    eta: float
    rho: float
    mu: float
    s0: float

    def alloc(self) -> MCResults:
        return _mc_alloc(self.periods)

    def simulate(self, reps: int, rand: np.random.RandomState) -> ndarray:
        v = np.full(shape=reps, fill_value=self.v0)
        X = np.empty(shape=(self.periods+1, reps))
        G = rand.normal(size=(2, self.periods, reps))
        np.multiply(G[1], np.sqrt(1-self.rho*self.rho), out=G[1])
        X[0] = 0
        for i in range(self.periods):
            g = G[0][i]
            w = G[1][i]
            vdt = np.sqrt(v*self.dt)
            X[i+1] = X[i] + (self.mu - v/2)*self.dt + vdt*(self.rho*g + w)
            v += self.k*(self.theta - v)*self.dt + self.eta*vdt*g
            np.maximum(v, .0, out=v)
        return self.s0*np.exp(X)

# ====================================================================
# ====================================================================
# ====================================================================
# ====================================================================
# ====================================================================
# ====================================================================
# ====================================================================
# ====================================================================
# ====================================================================

def main():

    reps = 1<<12
    rand = np.random.RandomState(5242)

    # dt = 1/12
    # gbm = GeometricBrownianMotion(12, 0.0, 0.2, dt, 4.0)
    # plot_mc(montecarlo(gbm, reps, rand), dt)

    # # times params
    # times = 60
    # dt = 1/2
    # sigma = .12
    # # cir params
    # v0 = .011
    # k = .03
    # eta = .14
    # theta = .07
    # gcir = GCIR(times, v0, k, theta, dt, eta)
    # plot_mc(montecarlo(gcir, reps, rand), dt, constant=False)
    # # hull-white
    # a = .012
    # r0 = 0.017
    # hw = HullWhite(times, r0, a, dt, sigma, gcir)
    # plot_mc(montecarlo(hw, reps, rand), dt, constant=False)

    # steps = 100
    # dt = 1/steps
    # a = 1
    # b = 2
    # bb = BrownianBridge(steps, dt, a, b)
    # plot_mc(montecarlo(bb, reps, rand), dt, constant=False)

    # steps = 100
    # dt = 1/steps
    # a = 1
    # b = 2
    # be = BrownianExcursion(steps, dt, a, b)
    # plot_mc(montecarlo(be, reps, rand), dt, constant=False)


    periods = 12
    dt = 1/12
    s0 = 4
    mu = .0
    v0 = .024
    theta = .024
    k = .2
    eta = .4
    rho = -.5
    hs = Heston(periods, dt, v0, k, theta, eta, rho, mu, s0)
    plot_mc(montecarlo(hs, reps, rand), dt)






if __name__ == "__main__":
    main()

