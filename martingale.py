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


def plot_mc(res: MCResults, dt: float):
    """simple MC plotting routine"""
    mean, err = res
    s0 = mean[0]
    ax = [dt*i for i in range(len(mean))]
    plt.errorbar(x=ax, y=mean, yerr=err)
    plt.ylim(s0*.95, s0*1.05)
    plt.plot([0, ax[-1]], [s0, s0], "r")
    plt.show()

# ====================================================================

@dataclass(frozen=True, slots=True)
class GeometricBrownianMotion(Martingale):
    times: int
    mu: float
    sigma: float
    dt: float
    s0: float

    def alloc(self) -> MCResults:
        return _mc_alloc(self.times)

    def simulate(self, reps: int, rand: np.random.RandomState) -> ndarray:
        """returns N GMB trajs, as a matrix"""
        x = np.empty(shape=(self.times+1, reps)) 
        shocks = rand.normal(
            size=(self.times, reps),
            scale=np.sqrt(self.dt)*self.sigma
        )
        x[1:] = (self.mu-.5*self.sigma*self.sigma)*self.dt + shocks
        np.add.accumulate(x[1:], out=x[1:], axis=0)
        np.exp(x[1:], out=x[1:])
        x[0] = self.s0
        np.multiply(x[1:], self.s0, out=x[1:])
        return x

# ====================================================================

def main():
    reps = 1<<14
    rand = np.random.RandomState(5242)
    dt = 1/12
    gbm = GeometricBrownianMotion(12, 0.0, 0.2, dt, 4.0)
    mc = montecarlo(gbm, reps, rand)
    plot_mc(mc, dt)


if __name__ == "__main__":
    main()

