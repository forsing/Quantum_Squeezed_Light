# Quantum_Squeezed_Light 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
==================================================================
Quantum Squeezed Light V1
Coherent Optical States
Single Mode Squeezing
Two Mode Squeezing
Quantum Photon Interference
Exact Global MAP
==================================================================

Loto 7/39

Python 3.11.13
Qiskit 1.4.4
Apple Silicon M1
16 GB RAM

Lokalna simulacija kvantnog sistema.

Bez klasicnog ML regresora.
Bez klasifikatora.
Bez matrice tezina W.
Bez projekcije Statevector -> 7 x 39.
Bez slucajnog generisanja kombinacija.
Bez mesanja istorijskih redova.

Matematicka adaptacija kvantne optike.

Jednomodni i dvomodni fotonski izvori
kombinuju se koherentnim sabiranjem amplituda.

Konacna projekcija dozvoljava tacno sedam
razlicitih brojeva.
"""


import random
import math
import heapq
import itertools

from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import HamiltonianGate


random.seed(39)
np.random.seed(39)


# ================================================================
# CSV FAJLOVI
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ================================================================
# GLOBALNA PODESAVANJA
# ================================================================

N = 39
K = 7

SINGLE_LEVELS = 8
PAIR_LEVELS = 4

SINGLE_QUBITS = 3
PAIR_QUBITS = 4

MAX_RUN = 4

TOTAL_COMBINATIONS = math.comb(N, K)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

DETAILS = False
INTERNAL_CHECKS = True

EPS = 1.0e-14
ATOL = 1.0e-9

EVALUATION_BATCH = 256

BASE_DISPLACEMENT = 0.42


# ================================================================
# PARAMETRI MEMORIJE KVADRATURA
# ================================================================

@dataclass(frozen=True)
class MemoryParameters:

    fast: float
    slow: float


MEMORY_GRID = (

    MemoryParameters(
        fast=0.55,
        slow=0.90,
    ),

    MemoryParameters(
        fast=0.75,
        slow=0.96,
    ),

    MemoryParameters(
        fast=0.88,
        slow=0.99,
    ),

)


# ================================================================
# PARAMETRI KVANTNE OPTIKE
# ================================================================

@dataclass(frozen=True)
class OpticalParameters:

    squeezing: float
    angle: float
    response: float


OPTICAL_GRID = tuple(

    OpticalParameters(
        squeezing=squeezing,
        angle=angle,
        response=response,
    )

    for squeezing in (
        0.025,
        0.080,
        0.160,
    )

    for angle in (
        0.0,
        math.pi / 2.0,
        math.pi,
        3.0 * math.pi / 2.0,
    )

    for response in (
        -0.08,
        0.08,
    )

)


# ================================================================
# STRUKTURE PODATAKA
# ================================================================

@dataclass
class QuadratureHistory:

    x: np.ndarray
    p: np.ndarray
    ordering: np.ndarray


@dataclass
class QuantumDistribution:

    order: np.ndarray
    single_amplitudes: np.ndarray
    pair_amplitudes: np.ndarray
    run_scores: tuple
    normalizer: float


@dataclass
class Prediction:

    combination: tuple
    probability: float
    amplitude: complex
    expanded_nodes: int


@dataclass
class Result:

    path: Path
    memory: MemoryParameters
    optical: OpticalParameters
    validation_nll: float
    test_nll: float
    prediction: Prediction
    distribution: QuantumDistribution
    history_size: int


# ================================================================
# POMOCNE FUNKCIJE
# ================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    values = sorted(
        int(number)
        for number in combination
    )

    if not values:
        return 0

    longest = 1
    current = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1
        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(combination):

    require(
        len(combination) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(combination)) == K,
        "NEXT ima duplikate."
    )

    require(
        min(combination) >= 1
        and max(combination) <= N,
        "NEXT je van opsega 1-39."
    )

    require(
        maximum_run(combination) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )


def verify_unitary(operator):

    identity = np.eye(
        operator.shape[0],
        dtype=np.complex128,
    )

    require(
        np.allclose(
            operator.conj().T @ operator,
            identity,
            atol=ATOL,
            rtol=0.0,
        ),
        "Fotonski operator nije unitaran."
    )


# ================================================================
# UCITAVANJE CSV
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Nedostaje CSV: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = (
                line.replace(",", " ")
                .replace(";", " ")
                .replace("\t", " ")
                .replace('"', "")
            )

            tokens = line.split()

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem {K} brojeva."
                )

            try:

                numbers = tuple(
                    int(token)
                    for token in tokens
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj van opsega."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= 100,
        "Nedovoljno istorijskih kola."
    )

    return draws


def make_indicators(draws):

    indicators = np.zeros(
        (len(draws), N),
        dtype=np.bool_,
    )

    indicators[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = True

    require(
        np.all(
            np.sum(
                indicators,
                axis=1,
            ) == K
        ),
        "Neispravna reprezentacija kola."
    )

    return indicators


# ================================================================
# FOTONSKI OPERATORI
# ================================================================

"""
Fockova baza:

|0>, |1>, ..., |d-1>

Operator anihilacije:

a |n> = sqrt(n) |n-1>

Operator kreacije:

a^dagger |n> = sqrt(n+1) |n+1>

Koristimo konacnu Fockovu bazu.

Zbog ogranicene dimenzije simulacija je
aproksimacija beskonacnog fotonskog prostora.
"""


@lru_cache(maxsize=None)
def annihilation_operator(levels):

    operator = np.zeros(
        (levels, levels),
        dtype=np.complex128,
    )

    for number in range(
        1,
        levels,
    ):

        operator[
            number - 1,
            number,
        ] = math.sqrt(number)

    return operator


@lru_cache(maxsize=None)
def creation_operator(levels):

    return (
        annihilation_operator(
            levels
        ).conj().T
    )


# ================================================================
# JEDNOMODNO KVANTNO SABIJANJE
# ================================================================

"""
Kompleksni parametar sabijanja:

zeta = r exp(i theta)

Operator sabijanja:

S(zeta) =
    exp[
        (conj(zeta) a^2
        - zeta (a^dagger)^2) / 2
    ]

Generator G je antihermitski.

Za Qiskit:

H = iG

HamiltonianGate realizuje:

exp(-iH) = exp(G)

Sabijanje povezuje Fockova stanja
koja se razlikuju za dva fotona.
"""


@lru_cache(maxsize=None)
def single_squeezing_circuit(
    squeezing,
    angle,
):

    a = annihilation_operator(
        SINGLE_LEVELS
    )

    creation = creation_operator(
        SINGLE_LEVELS
    )

    zeta = (
        float(squeezing)
        * np.exp(
            1j * float(angle)
        )
    )

    generator = 0.5 * (
        np.conj(zeta)
        * (a @ a)
        - zeta
        * (creation @ creation)
    )

    hamiltonian = (
        1j * generator
    )

    require(
        np.allclose(
            hamiltonian,
            hamiltonian.conj().T,
            atol=ATOL,
            rtol=0.0,
        ),
        "Jednomodni Hamiltonijan nije hermitski."
    )

    circuit = QuantumCircuit(
        SINGLE_QUBITS,
        name="SingleSqueezing",
    )

    circuit.append(
        HamiltonianGate(
            hamiltonian,
            time=1.0,
        ),
        range(SINGLE_QUBITS),
    )

    return circuit


@lru_cache(maxsize=None)
def single_squeezing_operator(
    squeezing,
    angle,
):

    circuit = single_squeezing_circuit(
        float(squeezing),
        float(angle),
    )

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    verify_unitary(
        operator
    )

    return operator


# ================================================================
# DVOMODNO KVANTNO SABIJANJE
# ================================================================

"""
Dva fotonska moda:

a i b

Operator dvomodnog sabijanja:

S2(zeta) =
    exp[
        conj(zeta) a b
        - zeta a^dagger b^dagger
    ]

Iz vakuuma nastaju parovi:

|0,0>
|1,1>
|2,2>
|3,3>

Za projekciju bez duplikata koristimo
odnos amplituda |1,1> i |0,0>.

Svaki parni doprinos mora biti sabran
sa ostalim amplitudama pre kvadriranja.
"""


@lru_cache(maxsize=None)
def pair_squeezing_circuit(
    squeezing,
    angle,
):

    a = annihilation_operator(
        PAIR_LEVELS
    )

    creation = creation_operator(
        PAIR_LEVELS
    )

    zeta = (
        float(squeezing)
        * np.exp(
            1j * float(angle)
        )
    )

    generator = (
        np.conj(zeta)
        * np.kron(a, a)
        - zeta
        * np.kron(
            creation,
            creation,
        )
    )

    hamiltonian = (
        1j * generator
    )

    require(
        np.allclose(
            hamiltonian,
            hamiltonian.conj().T,
            atol=ATOL,
            rtol=0.0,
        ),
        "Dvomodni Hamiltonijan nije hermitski."
    )

    circuit = QuantumCircuit(
        PAIR_QUBITS,
        name="TwoModeSqueezing",
    )

    circuit.append(
        HamiltonianGate(
            hamiltonian,
            time=1.0,
        ),
        range(PAIR_QUBITS),
    )

    return circuit


@lru_cache(maxsize=None)
def pair_source_amplitude(
    squeezing,
    angle,
):

    circuit = pair_squeezing_circuit(
        float(squeezing),
        float(angle),
    )

    state = Statevector.from_instruction(
        circuit
    )

    amplitudes = np.asarray(
        state.data,
        dtype=np.complex128,
    )

    vacuum = amplitudes[0]

    pair_index = (
        PAIR_LEVELS + 1
    )

    pair = amplitudes[
        pair_index
    ]

    require(
        abs(vacuum) > EPS,
        "Vakuumska amplituda para je nula."
    )

    require(
        abs(
            np.sum(
                np.abs(amplitudes) ** 2
            ) - 1.0
        ) < ATOL,
        "Dvomodno stanje nije normalizovano."
    )

    return complex(
        pair / vacuum
    )


# ================================================================
# KOHERENTNA STANJA
# ================================================================

"""
Koherentno stanje:

|alpha> =
    exp(-|alpha|^2/2)
    sum_n alpha^n / sqrt(n!) |n>

U konacnoj Fockovoj bazi koristimo projekciju
i ponovnu normalizaciju.

Kompleksno pomeranje:

alpha = alpha0 + response * (X + iP)

X i P predstavljaju dva istorijska signala
koji upravljaju optickim kvadraturama.
"""


SQRT_FACTORIAL = np.asarray(
    [
        math.sqrt(
            math.factorial(number)
        )

        for number in range(
            SINGLE_LEVELS
        )
    ],
    dtype=np.float64,
)


def coherent_states(alpha):

    alpha = np.asarray(
        alpha,
        dtype=np.complex128,
    )

    original_shape = alpha.shape

    flat = alpha.reshape(-1)

    states = np.empty(
        (
            len(flat),
            SINGLE_LEVELS,
        ),
        dtype=np.complex128,
    )

    states[:, 0] = 1.0

    for number in range(
        1,
        SINGLE_LEVELS,
    ):

        states[:, number] = (
            states[:, number - 1]
            * flat
            / math.sqrt(number)
        )

    norms = np.linalg.norm(
        states,
        axis=1,
        keepdims=True,
    )

    require(
        np.all(
            np.isfinite(norms)
        )
        and np.all(norms > EPS),
        "Koherentno stanje nema ispravnu normu."
    )

    states /= norms

    return states.reshape(
        original_shape
        + (SINGLE_LEVELS,)
    )


# ================================================================
# DIREKTNA QISKIT EVOLUCIJA KOHERENTNOG STANJA
# ================================================================

def direct_squeezed_state(
    alpha,
    parameters,
):

    initial = coherent_states(
        np.asarray(
            [alpha],
            dtype=np.complex128,
        )
    )[0]

    circuit = single_squeezing_circuit(
        parameters.squeezing,
        parameters.angle,
    )

    state = (
        Statevector(initial)
        .evolve(circuit)
    )

    output = np.asarray(
        state.data,
        dtype=np.complex128,
    )

    require(
        abs(
            np.vdot(
                output,
                output,
            ).real - 1.0
        ) < ATOL,
        "Qiskit stisnuto stanje nije normalizovano."
    )

    return output


# ================================================================
# HRONOLOSKA MEMORIJA KVADRATURA
# ================================================================

"""
Za svako poznato kolo:

u_t(i) = indicator_t(i) - 7/39

Brza memorija:

F_t = f F_(t-1) + (1-f) u_t

Spora memorija:

L_t = s L_(t-1) + (1-s) u_t

Kontrolne kvadrature:

X_t = F_t - L_t
P_t = L_t - L_(t-1)

Prva koordinata predstavlja razliku
kratkorocne i dugorocne dinamike.

Druga koordinata predstavlja promenu
sporije komponente.

Za sledece kolo koriste se samo podaci
koji su tada poznati.
"""


def build_quadrature_history(
    indicators,
    parameters,
):

    require(
        0.0 < parameters.fast
        < parameters.slow
        < 1.0,
        "Neispravni parametri kvadraturne memorije."
    )

    count = len(indicators)

    x = np.empty(
        (count, N),
        dtype=np.float64,
    )

    p = np.empty_like(x)

    fast_memory = np.zeros(
        N,
        dtype=np.float64,
    )

    slow_memory = np.zeros(
        N,
        dtype=np.float64,
    )

    for index, indicator in enumerate(
        indicators
    ):

        signal = (
            indicator.astype(
                np.float64
            )
            - K / N
        )

        previous_slow = (
            slow_memory.copy()
        )

        fast_memory = (
            parameters.fast
            * fast_memory
            + (
                1.0 - parameters.fast
            )
            * signal
        )

        slow_memory = (
            parameters.slow
            * slow_memory
            + (
                1.0 - parameters.slow
            )
            * signal
        )

        x[index] = (
            fast_memory
            - slow_memory
        )

        p[index] = (
            slow_memory
            - previous_slow
        )

    # Dinamicki poredak optickih modova
    # prema faznom uglu istorijskog signala.

    phase = np.arctan2(
        p,
        x,
    )

    ordering = np.argsort(
        phase,
        axis=1,
        kind="stable",
    ).astype(
        np.int16
    )

    require(
        np.all(
            np.sort(
                ordering,
                axis=1,
            )
            == np.arange(N)[None, :]
        ),
        "Neispravan poredak fotonskih modova."
    )

    return QuadratureHistory(
        x=x,
        p=p,
        ordering=ordering,
    )


# ================================================================
# KOMPLEKSNO POMERANJE
# ================================================================

def displacement(
    x,
    p,
    parameters,
):

    return (
        BASE_DISPLACEMENT
        + parameters.response
        * (
            x + 1j * p
        )
    )


# ================================================================
# GRUPNA PRIMENA QISKIT OPERATORA
# ================================================================

def batch_source_amplitudes(
    x,
    p,
    ordering,
    parameters,
):

    alpha = displacement(
        x,
        p,
        parameters,
    )

    coherent = coherent_states(
        alpha
    )

    operator = (
        single_squeezing_operator(
            parameters.squeezing,
            parameters.angle,
        )
    )

    evolved = (
        coherent.reshape(
            -1,
            SINGLE_LEVELS,
        )
        @ operator.T
    ).reshape(
        coherent.shape
    )

    vacuum = evolved[:, :, 0]

    require(
        np.min(
            np.abs(vacuum)
        ) > EPS,
        "Jednomodna vakuumska amplituda je nula."
    )

    single = (
        evolved[:, :, 1]
        / vacuum
    )

    rows = np.arange(
        len(ordering)
    )[:, None]

    single = single[
        rows,
        ordering,
    ]

    ordered_alpha = alpha[
        rows,
        ordering,
    ]

    phase = np.angle(
        ordered_alpha
    )

    # Faza parnog izvora zavisi od relativne
    # faze susednih optickih modova.

    relative_phase = (
        phase[:, 1:]
        - phase[:, :-1]
    )

    pair_base = pair_source_amplitude(
        parameters.squeezing * 0.20,
        parameters.angle,
    )

    pair = (
        pair_base
        * np.exp(
            1j * relative_phase
        )
    )

    require(
        np.all(
            np.isfinite(single)
        )
        and np.all(
            np.isfinite(pair)
        ),
        "Neispravne amplitude fotonskih izvora."
    )

    return (
        single,
        pair,
    )


# ================================================================
# KOHERENTNA INTERFERENCIJA POBUDJENJA
# ================================================================

"""
Za izabrani skup brojeva S postoje mogucnosti:

1. Pojedinacno pobudjenje jednog moda.
2. Zajednicko pobudjenje dva susedna moda.

Svaki izabrani mod mora pripadati tacno
jednom pobudjenju.

Za uzastopni blok izabranih optickih modova:

F_0 = 1
F_1 = a_1

F_j =
    a_j F_(j-1)
    +
    b_(j-1,j) F_(j-2)

a_j je amplituda pojedinacnog izvora.

b_(j-1,j) je amplituda parnog izvora.

Razliciti nacini formiranja istog skupa
sabiraju se koherentno.

Kvadriranje se primenjuje tek nakon sabiranja.

Za odvojene blokove amplitude se mnoze.

Ovo je projektovani model optickih izvora
sa ogranicenjem jednog pobudjenja po broju.
"""


def build_run_scores_batch(
    single,
    pair,
    count=K,
):

    batch, size = single.shape

    scores = [
        None
    ] * (count + 1)

    previous_two = np.ones(
        (batch, size + 1),
        dtype=np.complex128,
    )

    previous_one = single.copy()

    scores[1] = (
        np.abs(previous_one) ** 2
    )

    for length in range(
        2,
        count + 1,
    ):

        width = (
            size - length + 1
        )

        current = (
            single[:, length - 1:]
            * previous_one[:, :width]
            + pair[:, length - 2:]
            * previous_two[:, :width]
        )

        scores[length] = (
            np.abs(current) ** 2
        )

        previous_two = previous_one
        previous_one = current

    return tuple(scores)


# ================================================================
# EGZAKTNA NORMALIZACIJA
# ================================================================

"""
D(i,k) predstavlja ukupnu masu konfiguracija
sa k izabranih modova medju prvih i modova.

Postoje dve mogucnosti:

1. Poslednji mod nije izabran.

2. Poslednji mod zavrsava puni blok
   od l izabranih modova.

Za drugu mogucnost neposredno prethodni mod
mora biti neizabran ako postoji.

D(i,k) =
    D(i-1,k)
    +
    sum_l
        |F(i-l,l)|^2
        D(max(0,i-l-1), k-l)

Konacna normalizacija:

Z = D(39,7)

Svaka sedmorka ima jedinstvenu dekompoziciju
na maksimalne blokove izabranih modova.
"""


def normalization_batch(
    run_scores,
    count=K,
):

    batch, size = (
        run_scores[1].shape
    )

    dp = np.zeros(
        (
            size + 1,
            batch,
            count + 1,
        ),
        dtype=np.float64,
    )

    dp[0, :, 0] = 1.0

    for end in range(
        1,
        size + 1,
    ):

        # Poslednji mod nije izabran.

        dp[end] = dp[
            end - 1
        ]

        for length in range(
            1,
            min(
                end,
                count,
            ) + 1,
        ):

            start = (
                end - length
            )

            previous = max(
                0,
                start - 1,
            )

            block_score = (
                run_scores[length][
                    :,
                    start,
                ]
            )

            dp[
                end,
                :,
                length:,
            ] += (
                block_score[:, None]
                * dp[
                    previous,
                    :,
                    :count + 1 - length,
                ]
            )

    normalizers = dp[
        size,
        :,
        count,
    ]

    require(
        np.all(
            np.isfinite(normalizers)
        )
        and np.all(
            normalizers > EPS
        ),
        "Neispravna opticka normalizacija."
    )

    return normalizers


# ================================================================
# AMPLITUDE ISTORIJSKIH SEDMORKI
# ================================================================

def observed_amplitudes_batch(
    single,
    pair,
    ordering,
    targets,
    count=K,
):

    batch = len(targets)

    rows = np.arange(
        batch
    )

    ordered_targets = targets[
        rows[:, None],
        ordering,
    ]

    require(
        np.all(
            np.sum(
                ordered_targets,
                axis=1,
            ) == count
        ),
        "Istorijsko kolo ima pogresan broj elemenata."
    )

    positions = np.nonzero(
        ordered_targets
    )[1].reshape(
        batch,
        count,
    )

    previous_two = np.ones(
        batch,
        dtype=np.complex128,
    )

    previous_one = single[
        rows,
        positions[:, 0],
    ]

    for index in range(
        1,
        count,
    ):

        position = positions[
            :,
            index,
        ]

        previous_position = positions[
            :,
            index - 1,
        ]

        adjacent = (
            position
            == previous_position + 1
        )

        current = (
            single[
                rows,
                position,
            ]
            * previous_one
        )

        # Samo susedni fotonski modovi
        # mogu dobiti zajednicko pobudjenje.

        pair_values = pair[
            rows,
            position - 1,
        ]

        current += (
            adjacent
            * pair_values
            * previous_two
        )

        previous_two = previous_one
        previous_one = current

    return previous_one


# ================================================================
# NEGATIVE LOG LIKELIHOOD
# ================================================================

def evaluate_losses(
    history,
    indicators,
    parameters,
    end,
):

    require(
        0 < end < len(indicators),
        "Neispravan broj istorijskih prelaza."
    )

    losses = np.empty(
        end,
        dtype=np.float64,
    )

    for start in range(
        0,
        end,
        EVALUATION_BATCH,
    ):

        stop = min(
            start + EVALUATION_BATCH,
            end,
        )

        x = history.x[
            start:stop
        ]

        p = history.p[
            start:stop
        ]

        ordering = history.ordering[
            start:stop
        ]

        targets = indicators[
            start + 1:stop + 1
        ]

        single, pair = (
            batch_source_amplitudes(
                x,
                p,
                ordering,
                parameters,
            )
        )

        runs = build_run_scores_batch(
            single,
            pair,
            K,
        )

        normalizers = normalization_batch(
            runs,
            K,
        )

        observed = (
            observed_amplitudes_batch(
                single,
                pair,
                ordering,
                targets,
                K,
            )
        )

        scores = (
            np.abs(observed) ** 2
        )

        require(
            np.all(
                scores
                <= normalizers + ATOL
            ),
            "Verovatnoca istorijskog kola je veca od jedan."
        )

        current = np.full(
            len(scores),
            math.inf,
            dtype=np.float64,
        )

        positive = scores > 0.0

        current[positive] = (
            np.log(
                normalizers[positive]
            )
            - np.log(
                scores[positive]
            )
        )

        require(
            not np.any(
                np.isnan(current)
            ),
            "NLL sadrzi NaN."
        )

        losses[
            start:stop
        ] = current

    return losses


# ================================================================
# HRONOLOSKA PODELA
# ================================================================

def chronological_split(
    transition_count,
):

    train_end = int(
        transition_count
        * TRAIN_RATIO
    )

    validation_end = int(
        transition_count
        * (
            TRAIN_RATIO
            + VALID_RATIO
        )
    )

    require(
        0 < train_end
        < validation_end
        < transition_count,
        "Neispravna hronoloska podela."
    )

    return (
        train_end,
        validation_end,
    )


# ================================================================
# UCENJE OPTICKIH PARAMETARA
# ================================================================

def build_loss_table(
    history,
    indicators,
    end,
):

    table = {}

    for parameters in OPTICAL_GRID:

        table[parameters] = (
            evaluate_losses(
                history,
                indicators,
                parameters,
                end,
            )
        )

    return table


def choose_optical_parameters(
    table,
    end,
):

    best_parameters = None
    best_nll = math.inf

    for parameters, losses in table.items():

        require(
            0 < end <= len(losses),
            "Neispravan interval optickog treninga."
        )

        nll = float(
            np.mean(
                losses[:end]
            )
        )

        if nll < best_nll:

            best_nll = nll

            best_parameters = (
                parameters
            )

    require(
        best_parameters is not None,
        "Nisu izabrani parametri sabijanja."
    )

    return (
        best_parameters,
        best_nll,
    )


# ================================================================
# HRONOLOSKA VALIDACIJA KVADRATURA
# ================================================================

def select_memory(
    indicators,
    train_end,
    validation_end,
):

    best_memory = None
    best_validation = math.inf

    available = indicators[
        :validation_end + 1
    ]

    for memory in MEMORY_GRID:

        history = (
            build_quadrature_history(
                available,
                memory,
            )
        )

        table = build_loss_table(
            history,
            available,
            validation_end,
        )

        optical, training_nll = (
            choose_optical_parameters(
                table,
                train_end,
            )
        )

        validation_nll = float(
            np.mean(
                table[optical][
                    train_end:validation_end
                ]
            )
        )

        if DETAILS:

            print(
                f"FAST {memory.fast:.3f} | "
                f"SLOW {memory.slow:.3f} | "
                f"R {optical.squeezing:.4f} | "
                f"ANGLE {optical.angle:.4f} | "
                f"TRAIN {training_nll:.8f} | "
                f"VAL {validation_nll:.8f}"
            )

        if validation_nll < best_validation:

            best_validation = (
                validation_nll
            )

            best_memory = memory

        del table
        del history

    require(
        best_memory is not None,
        "Nije izabrana kvadraturna memorija."
    )

    return (
        best_memory,
        best_validation,
    )


# ================================================================
# NEZAVISNI TEST I ZAVRSNO UCENJE
# ================================================================

def evaluate_and_refit(
    history,
    indicators,
    validation_end,
):

    transition_count = (
        len(indicators) - 1
    )

    table = build_loss_table(
        history,
        indicators,
        transition_count,
    )

    # Izbor parametara koristi samo podatke
    # koji prethode test periodu.

    test_parameters, _ = (
        choose_optical_parameters(
            table,
            validation_end,
        )
    )

    test_nll = float(
        np.mean(
            table[test_parameters][
                validation_end:
            ]
        )
    )

    # Zavrsni izbor koristi sve istorijske prelaze.

    final_parameters, final_nll = (
        choose_optical_parameters(
            table,
            transition_count,
        )
    )

    return (
        final_parameters,
        test_nll,
        final_nll,
    )


# ================================================================
# DIREKTNA QISKIT NEXT PREDIKCIJA
# ================================================================

def build_next_distribution(
    history,
    parameters,
):

    x = history.x[-1]
    p = history.p[-1]

    order = history.ordering[
        -1
    ].copy()

    alpha = displacement(
        x,
        p,
        parameters,
    )

    single = np.empty(
        N,
        dtype=np.complex128,
    )

    # Svaki od 39 optickih modova prolazi
    # direktno kroz Qiskit Statevector.

    for position, number in enumerate(
        order
    ):

        state = direct_squeezed_state(
            alpha[number],
            parameters,
        )

        vacuum = state[0]

        require(
            abs(vacuum) > EPS,
            "NEXT vakuumska amplituda je nula."
        )

        single[position] = (
            state[1]
            / vacuum
        )

    ordered_alpha = alpha[
        order
    ]

    phases = np.angle(
        ordered_alpha
    )

    relative_phases = (
        phases[1:]
        - phases[:-1]
    )

    pair_base = pair_source_amplitude(
        parameters.squeezing * 0.20,
        parameters.angle,
    )

    pair = (
        pair_base
        * np.exp(
            1j * relative_phases
        )
    )

    # Nezavisna provera direktne evolucije
    # i grupne primene Qiskit operatora.

    reference_single, reference_pair = (
        batch_source_amplitudes(
            x[None, :],
            p[None, :],
            order[None, :],
            parameters,
        )
    )

    require(
        np.allclose(
            single,
            reference_single[0],
            atol=ATOL,
            rtol=0.0,
        ),
        "NEXT pojedinacne amplitude nisu saglasne."
    )

    require(
        np.allclose(
            pair,
            reference_pair[0],
            atol=ATOL,
            rtol=0.0,
        ),
        "NEXT parne amplitude nisu saglasne."
    )

    batch_runs = build_run_scores_batch(
        single[None, :],
        pair[None, :],
        K,
    )

    normalizer = float(
        normalization_batch(
            batch_runs,
            K,
        )[0]
    )

    run_scores = tuple(

        None
        if values is None
        else values[0].copy()

        for values in batch_runs

    )

    return QuantumDistribution(
        order=order,
        single_amplitudes=single,
        pair_amplitudes=pair,
        run_scores=run_scores,
        normalizer=normalizer,
    )


# ================================================================
# DIREKTNA AMPLITUDA SEDMORKE
# ================================================================

def combination_amplitude(
    distribution,
    combination,
):

    size = len(
        distribution.order
    )

    inverse = np.empty(
        size,
        dtype=np.int64,
    )

    inverse[
        distribution.order
    ] = np.arange(size)

    indices = (
        np.asarray(
            combination,
            dtype=np.int64,
        ) - 1
    )

    positions = np.sort(
        inverse[indices]
    )

    if len(positions) == 0:

        return complex(
            1.0,
            0.0,
        )

    single = (
        distribution.single_amplitudes
    )

    pair = (
        distribution.pair_amplitudes
    )

    previous_two = complex(
        1.0,
        0.0,
    )

    previous_one = single[
        positions[0]
    ]

    for index in range(
        1,
        len(positions),
    ):

        position = int(
            positions[index]
        )

        previous_position = int(
            positions[index - 1]
        )

        current = (
            single[position]
            * previous_one
        )

        if position == previous_position + 1:

            current += (
                pair[position - 1]
                * previous_two
            )

        previous_two = previous_one
        previous_one = current

    return complex(
        previous_one
    )


def combination_probability(
    distribution,
    combination,
):

    amplitude = (
        combination_amplitude(
            distribution,
            combination,
        )
    )

    return float(
        abs(amplitude) ** 2
        / distribution.normalizer
    )


# ================================================================
# EGZAKTNI GLOBALNI MAP
# ================================================================

"""
Svaka konfiguracija ima jedinstven raspored
maksimalnih blokova izabranih optickih modova.

Blok moze sadrzati od jednog do sedam modova.

Za svaki blok vec imamo kvadrat njegove
koherentne amplitude.

Dinamicko programiranje odredjuje gornju
granicu preostalog rezultata.

Prioritetna pretraga koristi te granice
za nalazenje globalnog maksimuma.

Ogranicenje od najvise cetiri uzastopna
broja primenjuje se na originalne loto brojeve.

Opticki poredak nije numericki poredak brojeva.
"""


def has_forbidden_run(
    mask,
    max_run,
):

    mask = int(mask)

    overlap = mask

    for shift in range(
        1,
        max_run + 1,
    ):

        overlap &= (
            mask >> shift
        )

        if overlap == 0:
            return False

    return overlap != 0


def decode_mask(
    mask,
    size,
):

    mask = int(mask)

    return tuple(

        index + 1

        for index in range(size)

        if mask & (
            1 << index
        )

    )


def logarithmic_run_scores(
    run_scores,
):

    output = [
        None
    ]

    for length in range(
        1,
        len(run_scores),
    ):

        values = run_scores[
            length
        ]

        logs = np.full(
            len(values),
            -math.inf,
            dtype=np.float64,
        )

        positive = (
            values > 0.0
        )

        logs[positive] = np.log(
            values[positive]
        )

        output.append(
            logs
        )

    return tuple(output)


def suffix_bounds(
    log_runs,
    size,
    count,
):

    bounds = np.full(
        (
            size + 2,
            count + 1,
        ),
        -math.inf,
        dtype=np.float64,
    )

    bounds[:, 0] = 0.0

    for position in range(
        size - 1,
        -1,
        -1,
    ):

        for remaining in range(
            1,
            count + 1,
        ):

            # Preskakanje trenutnog moda.

            best = float(
                bounds[
                    position + 1,
                    remaining,
                ]
            )

            limit = min(
                remaining,
                size - position,
            )

            for length in range(
                1,
                limit + 1,
            ):

                block = float(
                    log_runs[length][
                        position
                    ]
                )

                if not np.isfinite(block):
                    continue

                next_position = min(
                    size,
                    position + length + 1,
                )

                tail = float(
                    bounds[
                        next_position,
                        remaining - length,
                    ]
                )

                if not np.isfinite(tail):
                    continue

                score = (
                    block + tail
                )

                if score > best:

                    best = score

            bounds[
                position,
                remaining,
            ] = best

    return bounds


def build_block_masks(
    order,
    count,
):

    size = len(order)

    masks = [
        None
    ] * (count + 1)

    for length in range(
        1,
        count + 1,
    ):

        current = []

        for start in range(
            size - length + 1
        ):

            mask = 0

            for position in range(
                start,
                start + length,
            ):

                mask |= (
                    1 << int(
                        order[position]
                    )
                )

            current.append(
                mask
            )

        masks[length] = tuple(
            current
        )

    return tuple(masks)


def exact_global_map(
    distribution,
    count=K,
    max_run=MAX_RUN,
):

    order = distribution.order

    size = len(order)

    log_runs = logarithmic_run_scores(
        distribution.run_scores
    )

    bounds = suffix_bounds(
        log_runs,
        size,
        count,
    )

    block_masks = build_block_masks(
        order,
        count,
    )

    require(
        np.isfinite(
            bounds[0, count]
        ),
        "Nema fotonske konfiguracije trazene kardinalnosti."
    )

    serial = itertools.count()

    heap = [
        (
            -float(
                bounds[0, count]
            ),
            0,
            next(serial),
            0,
            count,
            0,
            0.0,
        )
    ]

    expanded = 0
    best_mask = None
    best_score = -math.inf

    while heap:

        (
            negative_bound,
            _,
            _,
            position,
            remaining,
            mask,
            accumulated,
        ) = heapq.heappop(
            heap
        )

        expanded += 1

        upper = -negative_bound

        if (
            best_mask is not None
            and upper < best_score - 1.0e-12
        ):

            break

        if remaining == 0:

            if accumulated > best_score:

                best_score = accumulated
                best_mask = mask

            # Prvi kompletan rezultat ima najvecu
            # dostignutu granicu prioritetnog reda.

            break

        if position >= size:
            continue

        # --------------------------------------------------------
        # Opcija 1: trenutni mod nije izabran.
        # --------------------------------------------------------

        skip_tail = float(
            bounds[
                position + 1,
                remaining,
            ]
        )

        if np.isfinite(skip_tail):

            skip_bound = (
                accumulated
                + skip_tail
            )

            heapq.heappush(
                heap,
                (
                    -skip_bound,
                    -(position + 1),
                    next(serial),
                    position + 1,
                    remaining,
                    mask,
                    accumulated,
                ),
            )

        # --------------------------------------------------------
        # Opcija 2: maksimalni blok izabranih modova.
        # --------------------------------------------------------

        limit = min(
            remaining,
            size - position,
        )

        for length in range(
            1,
            limit + 1,
        ):

            block_score = float(
                log_runs[length][
                    position
                ]
            )

            if not np.isfinite(block_score):
                continue

            next_position = min(
                size,
                position + length + 1,
            )

            next_remaining = (
                remaining - length
            )

            tail = float(
                bounds[
                    next_position,
                    next_remaining,
                ]
            )

            if not np.isfinite(tail):
                continue

            added_mask = block_masks[
                length
            ][position]

            require(
                mask & added_mask == 0,
                "Duplirano fotonsko pobudjenje."
            )

            next_mask = (
                mask | added_mask
            )

            if has_forbidden_run(
                next_mask,
                max_run,
            ):

                continue

            next_score = (
                accumulated
                + block_score
            )

            next_bound = (
                next_score + tail
            )

            heapq.heappush(
                heap,
                (
                    -next_bound,
                    -next_position,
                    next(serial),
                    next_position,
                    next_remaining,
                    next_mask,
                    next_score,
                ),
            )

    require(
        best_mask is not None,
        "Globalni MAP nema dozvoljeno resenje."
    )

    combination = decode_mask(
        best_mask,
        size,
    )

    require(
        len(combination) == count,
        "MAP nema trazenu kardinalnost."
    )

    require(
        maximum_run(combination)
        <= max_run,
        "MAP ima nedozvoljeni uzastopni niz."
    )

    if size == N and count == K:

        verify_combination(
            combination
        )

    amplitude = combination_amplitude(
        distribution,
        combination,
    )

    direct_score = (
        abs(amplitude) ** 2
    )

    require(
        direct_score > 0.0,
        "NEXT amplituda je nula."
    )

    require(
        math.isclose(
            math.log(direct_score),
            best_score,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Direktna amplituda i globalni MAP nisu saglasni."
    )

    probability = (
        direct_score
        / distribution.normalizer
    )

    require(
        0.0 < probability <= 1.0 + ATOL,
        "Neispravna NEXT verovatnoca."
    )

    return Prediction(
        combination=combination,
        probability=probability,
        amplitude=amplitude,
        expanded_nodes=expanded,
    )


# ================================================================
# INTERNA PROVERA KOHERENTNIH STANJA
# ================================================================

def check_coherent_states():

    alpha = np.asarray(
        [
            0.0 + 0.0j,
            0.10 + 0.0j,
            0.35 + 0.15j,
            0.42 - 0.12j,
            0.60 + 0.08j,
        ],
        dtype=np.complex128,
    )

    states = coherent_states(
        alpha
    )

    norms = np.sum(
        np.abs(states) ** 2,
        axis=1,
    )

    require(
        np.allclose(
            norms,
            1.0,
            atol=ATOL,
            rtol=0.0,
        ),
        "Koherentna stanja nisu normalizovana."
    )

    require(
        abs(
            states[0, 0] - 1.0
        ) < ATOL,
        "Nulto pomeranje nije vakuum."
    )

    require(
        np.max(
            np.abs(
                states[0, 1:]
            )
        ) < ATOL,
        "Vakuum ima neocekivana pobudjenja."
    )

    for index, value in enumerate(
        alpha
    ):

        reference = np.asarray(
            [
                value ** number
                / SQRT_FACTORIAL[number]

                for number in range(
                    SINGLE_LEVELS
                )
            ],
            dtype=np.complex128,
        )

        reference /= np.linalg.norm(
            reference
        )

        require(
            np.allclose(
                states[index],
                reference,
                atol=ATOL,
                rtol=0.0,
            ),
            "Koherentna rekurencija nije ispravna."
        )


# ================================================================
# INTERNA PROVERA STISNUTOG VAKUUMA
# ================================================================

def check_squeezed_vacuum():

    parameters = OpticalParameters(
        squeezing=0.16,
        angle=0.70,
        response=0.08,
    )

    state = direct_squeezed_state(
        0.0 + 0.0j,
        parameters,
    )

    odd_probability = float(
        np.sum(
            np.abs(
                state[1::2]
            ) ** 2
        )
    )

    require(
        odd_probability < 1.0e-12,
        "Stisnuti vakuum ima neparne fotone."
    )

    require(
        abs(state[2]) > EPS,
        "Sabijanje nije proizvelo parno pobudjenje."
    )

    displaced = direct_squeezed_state(
        0.42 + 0.12j,
        parameters,
    )

    require(
        abs(displaced[1]) > EPS,
        "Pomereno stanje nema pojedinacno pobudjenje."
    )


# ================================================================
# INTERNA PROVERA KVADRATURA
# ================================================================

def check_quadrature_squeezing():

    a = annihilation_operator(
        SINGLE_LEVELS
    )

    creation = creation_operator(
        SINGLE_LEVELS
    )

    x_operator = (
        a + creation
    ) / math.sqrt(2.0)

    p_operator = (
        a - creation
    ) / (
        1j * math.sqrt(2.0)
    )

    parameters = OpticalParameters(
        squeezing=0.08,
        angle=0.0,
        response=0.08,
    )

    state = direct_squeezed_state(
        0.0 + 0.0j,
        parameters,
    )

    def variance(operator):

        mean = np.vdot(
            state,
            operator @ state,
        )

        second = np.vdot(
            state,
            operator @ (
                operator @ state
            ),
        )

        return float(
            (
                second - mean * mean
            ).real
        )

    x_variance = variance(
        x_operator
    )

    p_variance = variance(
        p_operator
    )

    require(
        x_variance < 0.5,
        "X kvadratura nije sabijena."
    )

    require(
        p_variance > 0.5,
        "P kvadratura nije prosirena."
    )

    # Slabo sabijanje se poredi sa idealnim
    # izrazom uz toleranciju Fockovog odsecanja.

    expected_x = (
        0.5
        * math.exp(
            -2.0 * parameters.squeezing
        )
    )

    expected_p = (
        0.5
        * math.exp(
            2.0 * parameters.squeezing
        )
    )

    require(
        abs(
            x_variance - expected_x
        ) < 1.0e-5,
        "X varijansa odstupa od ocekivanog sabijanja."
    )

    require(
        abs(
            p_variance - expected_p
        ) < 1.0e-5,
        "P varijansa odstupa od ocekivanog sabijanja."
    )


# ================================================================
# INTERNA PROVERA DVOMODNOG SABIJANJA
# ================================================================

def check_pair_squeezing():

    circuit = pair_squeezing_circuit(
        0.08,
        0.35,
    )

    state = Statevector.from_instruction(
        circuit
    )

    amplitudes = np.asarray(
        state.data,
        dtype=np.complex128,
    )

    for first in range(
        PAIR_LEVELS
    ):

        for second in range(
            PAIR_LEVELS
        ):

            index = (
                first
                + PAIR_LEVELS * second
            )

            if first != second:

                require(
                    abs(
                        amplitudes[index]
                    ) < 1.0e-10,
                    "Dvomodno sabijanje ima nesaglasna zauzeca."
                )

    require(
        abs(
            amplitudes[
                PAIR_LEVELS + 1
            ]
        ) > EPS,
        "Nema dvomodnog pobudjenja."
    )

    zero = pair_source_amplitude(
        0.0,
        0.0,
    )

    require(
        abs(zero) < ATOL,
        "Nulto sabijanje daje parno pobudjenje."
    )


# ================================================================
# NEZAVISNA ENUMERACIJA NACINA POBUDJENJA
# ================================================================

def brute_source_amplitude(
    single,
    pair,
    selected,
):

    selected = tuple(
        sorted(
            int(position)
            for position in selected
        )
    )

    if not selected:

        return complex(
            1.0,
            0.0,
        )

    first = selected[0]

    amplitude = (
        single[first]
        * brute_source_amplitude(
            single,
            pair,
            selected[1:],
        )
    )

    if (
        len(selected) >= 2
        and selected[1] == first + 1
    ):

        amplitude += (
            pair[first]
            * brute_source_amplitude(
                single,
                pair,
                selected[2:],
            )
        )

    return amplitude


# ================================================================
# INTERNA PROVERA NORMALIZACIJE I MAP
# ================================================================

def check_exact_distribution():

    size = 13
    count = 5
    max_run = 3

    order = np.asarray(
        [
            5, 1, 8, 3, 11, 0, 7,
            4, 12, 2, 10, 6, 9,
        ],
        dtype=np.int64,
    )

    coordinates = np.arange(
        size,
        dtype=np.float64,
    )

    single = (
        0.42
        + 0.05
        * np.sin(
            coordinates * 0.83
        )
        + 0.03j
        * np.cos(
            coordinates * 0.57
        )
    )

    pair = (
        0.025
        * np.exp(
            1j
            * coordinates[:-1]
            * 0.41
        )
    )

    runs = build_run_scores_batch(
        single[None, :],
        pair[None, :],
        count,
    )

    normalizer = float(
        normalization_batch(
            runs,
            count,
        )[0]
    )

    score_tuple = tuple(

        None
        if values is None
        else values[0].copy()

        for values in runs

    )

    distribution = QuantumDistribution(
        order=order,
        single_amplitudes=single,
        pair_amplitudes=pair,
        run_scores=score_tuple,
        normalizer=normalizer,
    )

    inverse = np.empty(
        size,
        dtype=np.int64,
    )

    inverse[order] = np.arange(
        size
    )

    brute_mass = 0.0
    brute_maximum = -math.inf

    for combination in itertools.combinations(
        range(1, size + 1),
        count,
    ):

        positions = inverse[
            np.asarray(
                combination,
                dtype=np.int64,
            ) - 1
        ]

        amplitude = brute_source_amplitude(
            single,
            pair,
            positions,
        )

        reference = combination_amplitude(
            distribution,
            combination,
        )

        require(
            np.isclose(
                amplitude,
                reference,
                atol=1.0e-12,
                rtol=1.0e-9,
            ),
            "Rekurencija optickih amplituda nije ispravna."
        )

        score = abs(
            amplitude
        ) ** 2

        brute_mass += score

        if (
            maximum_run(combination)
            <= max_run
        ):

            brute_maximum = max(
                brute_maximum,
                score,
            )

    require(
        math.isclose(
            brute_mass,
            normalizer,
            rel_tol=1.0e-9,
            abs_tol=1.0e-12,
        ),
        "Opticka normalizacija nije jednaka potpunoj pretrazi."
    )

    prediction = exact_global_map(
        distribution,
        count=count,
        max_run=max_run,
    )

    require(
        math.isclose(
            prediction.probability,
            brute_maximum / brute_mass,
            rel_tol=1.0e-9,
            abs_tol=1.0e-14,
        ),
        "Globalni MAP nije jednak potpunoj pretrazi."
    )


# ================================================================
# INTERNA PROVERA GRANICNOG SLUCAJA
# ================================================================

def check_uncoupled_sources():

    amplitude = 0.42

    single = np.full(
        (1, N),
        amplitude,
        dtype=np.complex128,
    )

    pair = np.zeros(
        (1, N - 1),
        dtype=np.complex128,
    )

    runs = build_run_scores_batch(
        single,
        pair,
        K,
    )

    normalizer = float(
        normalization_batch(
            runs,
            K,
        )[0]
    )

    expected = (
        TOTAL_COMBINATIONS
        * amplitude ** (2 * K)
    )

    require(
        math.isclose(
            normalizer,
            expected,
            rel_tol=1.0e-9,
            abs_tol=1.0e-10,
        ),
        "Neispravan granicni slucaj nezavisnih izvora."
    )


# ================================================================
# INTERNA PROVERA GRUPNE PREDIKCIJE
# ================================================================

def check_batch_prediction():

    coordinates = np.arange(
        N,
        dtype=np.float64,
    )

    x = (
        0.15
        * np.sin(
            coordinates * 0.71
        )
    )

    p = (
        0.08
        * np.cos(
            coordinates * 0.39
        )
    )

    order = np.argsort(
        np.arctan2(p, x),
        kind="stable",
    )

    parameters = OpticalParameters(
        squeezing=0.08,
        angle=math.pi / 2.0,
        response=0.08,
    )

    single, pair = batch_source_amplitudes(
        x[None, :],
        p[None, :],
        order[None, :],
        parameters,
    )

    alpha = displacement(
        x,
        p,
        parameters,
    )

    for position, number in enumerate(
        order
    ):

        state = direct_squeezed_state(
            alpha[number],
            parameters,
        )

        reference = (
            state[1] / state[0]
        )

        require(
            np.isclose(
                reference,
                single[0, position],
                atol=ATOL,
                rtol=0.0,
            ),
            "Grupna i direktna evolucija se razlikuju."
        )

    require(
        pair.shape == (1, N - 1),
        "Pogresan broj izvora fotonskih parova."
    )


# ================================================================
# INTERNA PROVERA HRONOLOGIJE
# ================================================================

def check_chronology():

    draws = np.asarray(
        [
            [1, 5, 9, 14, 21, 26, 39],
            [2, 6, 10, 15, 22, 27, 38],
            [3, 7, 11, 16, 23, 28, 37],
            [4, 8, 12, 17, 24, 29, 36],
            [5, 9, 13, 18, 25, 30, 35],
            [6, 10, 14, 19, 26, 31, 34],
        ],
        dtype=np.int64,
    )

    indicators = make_indicators(
        draws
    )

    for memory in MEMORY_GRID:

        complete = (
            build_quadrature_history(
                indicators,
                memory,
            )
        )

        for end in range(
            1,
            len(indicators) + 1,
        ):

            prefix = (
                build_quadrature_history(
                    indicators[:end],
                    memory,
                )
            )

            require(
                np.allclose(
                    prefix.x,
                    complete.x[:end],
                    atol=ATOL,
                    rtol=0.0,
                ),
                "Buduca kola menjaju X kvadraturu."
            )

            require(
                np.allclose(
                    prefix.p,
                    complete.p[:end],
                    atol=ATOL,
                    rtol=0.0,
                ),
                "Buduca kola menjaju P kvadraturu."
            )

            require(
                np.array_equal(
                    prefix.ordering,
                    complete.ordering[:end],
                ),
                "Buduca kola menjaju fazni poredak."
            )


# ================================================================
# INTERNE PROVERE
# ================================================================

def run_internal_checks():

    check_coherent_states()

    check_squeezed_vacuum()

    check_quadrature_squeezing()

    check_pair_squeezing()

    check_uncoupled_sources()

    check_batch_prediction()

    check_exact_distribution()

    check_chronology()

    if DETAILS:

        print(
            "INTERNE PROVERE | OK"
        )


# ================================================================
# OBRADA JEDNOG CSV FAJLA
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    indicators = make_indicators(
        draws
    )

    transition_count = (
        len(draws) - 1
    )

    train_end, validation_end = (
        chronological_split(
            transition_count
        )
    )

    # ------------------------------------------------------------
    # 1. Hronoloska validacija kvadraturne memorije.
    # ------------------------------------------------------------

    memory, validation_nll = (
        select_memory(
            indicators,
            train_end,
            validation_end,
        )
    )

    # ------------------------------------------------------------
    # 2. Kompletna istorija optickih kvadratura.
    # ------------------------------------------------------------

    history = build_quadrature_history(
        indicators,
        memory,
    )

    require(
        len(history.x) - 1
        == transition_count,
        "Nisu obradjeni svi istorijski prelazi."
    )

    # ------------------------------------------------------------
    # 3. Nezavisan test i zavrsno ucenje.
    # ------------------------------------------------------------

    (
        final_optical,
        test_nll,
        final_nll,
    ) = evaluate_and_refit(
        history,
        indicators,
        validation_end,
    )

    # ------------------------------------------------------------
    # 4. Direktna Qiskit NEXT predikcija.
    # ------------------------------------------------------------

    distribution = (
        build_next_distribution(
            history,
            final_optical,
        )
    )

    # ------------------------------------------------------------
    # 5. Egzaktni globalni maksimum.
    # ------------------------------------------------------------

    prediction = exact_global_map(
        distribution
    )

    if DETAILS:

        print(
            f"ISTORIJA    | {len(draws)}"
        )

        print(
            f"PRELAZI     | {transition_count}"
        )

        print(
            f"FAST        | {memory.fast:.6f}"
        )

        print(
            f"SLOW        | {memory.slow:.6f}"
        )

        print(
            f"SQUEEZING   | {final_optical.squeezing:.6f}"
        )

        print(
            f"ANGLE       | {final_optical.angle:.6f}"
        )

        print(
            f"RESPONSE    | {final_optical.response:.6f}"
        )

        print(
            f"FINAL NLL   | {final_nll:.8f}"
        )

        print(
            f"NORMALIZER  | {distribution.normalizer:.12e}"
        )

        print(
            f"MAP NODES   | {prediction.expanded_nodes}"
        )

        print(
            f"AMPLITUDE   | {prediction.amplitude}"
        )

        print(
            f"P(NEXT)     | {prediction.probability:.12e}"
        )

    return Result(
        path=path,
        memory=memory,
        optical=final_optical,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        distribution=distribution,
        history_size=len(draws),
    )


# ================================================================
# PROVERA IDENTICNIH NEXT REZULTATA
# ================================================================

def check_identical_predictions(results):

    for first, second in itertools.combinations(
        results,
        2,
    ):

        if (
            first.prediction.combination
            != second.prediction.combination
        ):

            continue

        distribution_a = (
            first.distribution
        )

        distribution_b = (
            second.distribution
        )

        same_order = np.array_equal(
            distribution_a.order,
            distribution_b.order,
        )

        same_single = np.allclose(
            distribution_a.single_amplitudes,
            distribution_b.single_amplitudes,
            atol=1.0e-12,
            rtol=1.0e-10,
        )

        same_pair = np.allclose(
            distribution_a.pair_amplitudes,
            distribution_b.pair_amplitudes,
            atol=1.0e-12,
            rtol=1.0e-10,
        )

        print()

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(
            first.path.name
        )

        print(
            second.path.name
        )

        if (
            same_order
            and same_single
            and same_pair
        ):

            print(
                "UPOZORENJE | Jednaka opticka stanja."
            )

            print(
                "Proveriti ulaze i mogucu degeneraciju."
            )

        else:

            print(
                "Razlicite opticke amplitude daju isti MAP."
            )

        if DETAILS:

            print(
                f"ISTORIJA A | {first.history_size}"
            )

            print(
                f"ISTORIJA B | {second.history_size}"
            )

            print(
                f"P NEXT A   | {first.prediction.probability:.12e}"
            )

            print(
                f"P NEXT B   | {second.prediction.probability:.12e}"
            )


# ================================================================
# ISPIS
# ================================================================

def print_header():

    print("=" * 66)

    print(
        "Quantum Squeezed Light V1"
    )

    print(
        "Coherent States | Adaptive Quadrature Squeezing"
    )

    print(
        "Qiskit Single Mode and Two Mode Interference"
    )

    print(
        "Exact Optical Normalization | Exact Global MAP"
    )

    print("=" * 66)


def print_result(result):

    print()

    print(
        result.path.name
    )

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | "
        f"{format_combination(result.prediction.combination)}"
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if INTERNAL_CHECKS:

        run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_identical_predictions(
        results
    )

    print()

    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Squeezed Light V1
Coherent States | Adaptive Quadrature Squeezing
Qiskit Single Mode and Two Mode Interference
Exact Optical Normalization | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.55111359
TEST       | NLL 16.55156775
NEXT       | 03 11 19 25 32 33 35

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.55443449
TEST       | NLL 16.55015843
NEXT       | 03 05 19 20 25 32 35

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.55716702
TEST       | NLL 16.54070919
NEXT       | 04 07 13 20 21 28 34

==================================================================
"""



"""
Quantum Squeezed Light V1.

Nova korisna ideja — preraspodela kvantne neodređenosti između dve kvadrature.

Za NEXT koristim:
- Coherent State — početno stanje izvedeno iz istorijskih kola.
- Quantum Squeezing — kontrolisano sabijanje jedne kvadrature i širenje druge.
- Adaptive Squeezing Angle — učenje intenziteta i ugla sabijanja.
- Displaced Squeezed State — pomeranje stanja koje omogućava i neparan broj pobuđenja, uključujući sedam.
- NEXT — zajednička raspodela sedmorki iz kvantnih amplituda.
Posebno je interesantno adaptivno upravljanje neodređenošću modela.

Quantum bez klasičnog ML prediktora, uz Qiskit simulaciju diskretizovanog fotonskog prostora.

Za sedam pobuđenja kombinujem pomereno stisnuto stanje sa stvaranjem parova. 
Qiskit će računati obe vrste amplituda.


- Koherentna stanja izvedena iz istorijskih kola.
- Jednomodno i dvomodno kvantno sabijanje.
- Učenje intenziteta i ugla sabijanja.
- Interferencija pojedinačnih i parnih pobuđenja.
- Qiskit HamiltonianGate direktno određuje amplitude predikcije.
- Egzaktna normalizacija i globalni MAP.

Bez klasičnog ML prediktora. 
Fotonski prostor je ograničen na osam nivoa za pojedinačni mod i četiri nivoa po modu za dvomodno sabijanje. 
Klasični deo bira parametre i dekodira kvantnu raspodelu.


Specifičnost ovog modela: ista sedmorka može nastati različitim kombinacijama pojedinačnih i parnih pobuđenja. 
Njihove kompleksne amplitude sabiraju se pre izračunavanja verovatnoće.

Pregledao sam konstrukciju Hamiltonijana, rekurenciju amplituda, normalizaciju, hronološke indekse i MAP algoritam. 
"""
