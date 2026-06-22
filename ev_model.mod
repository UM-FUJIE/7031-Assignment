# ==============================================================================
# Model Definition: EV Battery Thermal & Power Management Optimal Control
# Formulation based on Pontryagin's Minimum Principle (PMP) via Nonlinear NLP
# ==============================================================================

# --- Temporal Parameters & Grid Discretization ---
param N_int;                  # Number of control intervals
param dt;                     # Time step size (s)
param t0;                     # Initialization time (s)
param tf;                     # Terminal horizon time (s)

# --- Index Sets ---
set NODES = 0..N_int;         # State variable nodes (Euler grid)
set STEPS = 1..N_int;         # Control input intervals

# --- Plant Dynamics & Thermophysical Parameters ---
param m;                      # Lumped thermal mass of cell array (kg)
param Cb;                     # Specific heat capacity (J/(kg*K))
param h;                      # Convective heat transfer coefficient (W/(m^2*K))
param A;                      # Effective surface area for cooling (m^2)
param T_amb;                  # Baseline ambient temperature (degC)
param dUoc_dT;                # Entropic heat coefficient (dU_oc/dT)
param U_oc;                   # Nominal open-circuit voltage (V)
param Q_capacity;             # Total battery capacity battery pack (Ah)

# --- Objective Function Weighting Factors ---
param c1;                     # Penalty factor for tracking error (P_req - P_batt)^2
param c2;                     # Linear weighting factor for electricity consumption
param B0;                     # Arrhenius pre-exponential factor for degradation
param Ea;                     # Activation energy for capacity fade (J/mol)
param Rg;                     # Universal gas constant (J/(mol*K))
param z;                      # Power law exponent for degradation modeling
param P_req;                  # Total propulsion power request (W)

# --- Boundary & Path Boundary Conditions ---
param T_init;                 # Initial state temperature (degC)
param SoC_init;               # Initial state of charge
param T_max;                  # Upper threshold for state path constraint (degC)

# --- Operational Actuator Envelopes ---
param P_batt_min;             # Lower bounds on battery power delivery
param P_batt_max;             # Upper bounds on battery power delivery
param eps_smooth;             # Regularization parameter for singularity avoidance
param BigM;                   # Relaxation multiplier for path constraint formulation
param apply_temp_constraint binary; # Logical indicator for state constraint activation

# --- Optimization Decision Variables ---
var P_batt {STEPS};           # Control input: Battery power trajectory
var T {NODES};                # State variable: Temperature trajectory
var SoC {NODES};              # State variable: State of Charge trajectory
var lambda {NODES};           # Co-state variable associated with thermal dynamics

# --- Intermediate Algebraic Expressions ---
var T_K {i in STEPS} = T[i-1] + 273.15;

var L3 {i in STEPS} = B0 * exp(-Ea / (Rg * T_K[i])) * ((P_batt[i]^2 + eps_smooth)^((z-1)/2)) * P_batt[i];

var stage_cost {i in STEPS} = c1 * (P_req - P_batt[i])^2 + c2 * P_batt[i] + L3[i];

# Thermal dynamics representing coupled internal resistance loss and convective dissipation
var T_dot {i in STEPS} = (1 / (m * Cb)) * (2.5e-5 * P_batt[i]^2 - h * A * (T[i-1] - T_amb));

# Co-state differential equations derived from the Hamiltonian derivative w.r.t state T
var lambda_dot {i in STEPS} = - (L3[i] * Ea / (Rg * T_K[i]^2));

# Partial derivative of the degradation Lagrangian cost component w.r.t control input
var dL3_dP {i in STEPS} = B0 * exp(-Ea / (Rg * T_K[i])) * z * ((P_batt[i]^2 + eps_smooth)^((z-2)/2)) * P_batt[i];

# --- Objective Definition ---
minimize Total_Cost:
    sum {i in STEPS} stage_cost[i] * dt;

# --- Boundary and Transversality Conditions ---
subject to T_initial: 
    T[0] = T_init;

subject to SoC_initial: 
    SoC[0] = SoC_init;

subject to lambda_terminal: 
    lambda[N_int] = 0;

# --- State & Co-state Dynamic Constraints (Explicit Euler) ---
subject to T_dynamics {i in STEPS}:
    T[i] = T[i-1] + dt * T_dot[i];

subject to SoC_dynamics {i in STEPS}:
    SoC[i] = SoC[i-1] - dt * P_batt[i] / (U_oc * Q_capacity * 3600);

subject to lambda_dynamics {i in STEPS}:
    lambda[i] = lambda[i-1] + dt * lambda_dot[i];

# --- First-Order Optimality Condition (PMP Stationarity) ---
subject to hamiltonian_stationarity {i in STEPS}:
    -2 * c1 * (P_req - P_batt[i]) + c2 + dL3_dP[i] + lambda[i-1] * (5.0e-5 * P_batt[i]) / (m * Cb) = 0;

# --- Actuator and State Bounds ---
subject to power_lower {i in STEPS}: P_batt[i] >= P_batt_min;
subject to power_upper {i in STEPS}: P_batt[i] <= P_batt_max;
subject to soc_lower {j in NODES}: SoC[j] >= 0;
subject to soc_upper {j in NODES}: SoC[j] <= 1;

# --- State Path Constraint Formulation (Relaxed Mixed-Integer Structure) ---
subject to temp_limit {j in NODES}:
    T[j] <= T_max + BigM * (1 - apply_temp_constraint);
