import math
import matplotlib.pyplot as plt

# =============================================================================
# PMSM Field-Oriented Control (FOC) + Speed Controller (dq-frame motor model)
# -----------------------------------------------------------------------------
# This script simulates a Permanent Magnet Synchronous Motor (PMSM) using
# the standard dq (rotor reference frame) electrical model.
#
# Control architecture:
#   Speed PI  -> generates Iq_ref (torque-producing current reference)
#   Current PI (dq) + decoupling -> generates vd/vq (dq voltage commands)
#   dq motor plant -> updates Id/Iq and computes electromagnetic torque
#   Mechanical plant -> updates rotor speed omega_m
#   Angle update -> updates electrical angle theta for coordinate transforms
#
# Notes:
# - Motor is simulated directly in dq (Id/Iq are the plant states).
# - abc phase currents (Ia/Ib/Ic) are derived from Id/Iq ONLY for plotting.
# - Clarke/Park (abc->dq) is included for completeness but is not used here
#   since abc currents are not used as plant states or "measured" signals.
# =============================================================================

# ----------------------------- Motor / inverter parameters -------------------
Rated_Power = 50000  # W (not used in calculations yet; informational)
Vdc = 400            # DC bus voltage (V)

# Electrical parameters (PMSM dq model)
Rs = 0.015           # Stator resistance (ohm)
Ld = 0.35e-3         # d-axis inductance (H)
Lq = 0.45e-3         # q-axis inductance (H)
lamda_m = 0.085      # PM flux linkage (Wb)
p = 4                # Pole pairs

# Mechanical parameters
J = 0.02             # Rotor inertia (kg*m^2)
B = 0.001            # Viscous friction (N*m*s)
Tf = 0.5             # Coulomb friction magnitude (N*m)

# ----------------------------- Initial conditions ----------------------------
Ia = 0               # Phase A current (A) - used only for plotting after reconstruction
Ib = 0               # Phase B current (A)
Ic = 0               # Phase C current (A)

theta = 0            # Electrical angle (rad)
omega_m = 0          # Mechanical speed (rad/s)

# ----------------------------- Controller gains ------------------------------
# Current loop (inner) PI gains (tuned for fast current response)
Kp_c = 2
Ki_c = 2000

# Speed loop (outer) PI gains (tuned for slower speed dynamics)
Kp_s = 0.5
Ki_s = 20

# ----------------------------- Simulation settings ---------------------------
dt = 1e-5            # Simulation timestep (s)
sim_time = 10        # Total simulation time (s)

# Integrator states for PI controllers
integral_error = 0   # speed PI integrator (acts on speed error)
integral_Id = 0      # d-axis current PI integrator
integral_Iq = 0      # q-axis current PI integrator

# Inverter voltage limit for SVPWM linear region
# Vmax ≈ Vdc/sqrt(3) is the max achievable fundamental voltage magnitude in dq
Vmax = Vdc / math.sqrt(3)


# =============================================================================
# Coordinate transforms
# =============================================================================
def clarke_park_transform(Ia, Ib, Ic, theta):
    """
    Convert 3-phase currents (abc) to dq currents using Clarke + Park transforms.

    Clarke (abc -> alpha-beta):
      I_alpha = (2/3)*(Ia - 0.5*Ib - 0.5*Ic)
      I_beta  = (2/3)*(sqrt(3)/2*Ib - sqrt(3)/2*Ic)

    Park (alpha-beta -> dq):
      Id = I_alpha*cos(theta) + I_beta*sin(theta)
      Iq = -I_alpha*sin(theta) + I_beta*cos(theta)

    NOTE: Not used in this dq-state simulation (kept for completeness / future use).
    """
    I_alpha = (2/3) * (Ia - 0.5*Ib - 0.5*Ic)
    I_beta = (2/3) * ((math.sqrt(3)/2)*Ib - (math.sqrt(3)/2)*Ic)

    c = math.cos(theta)
    s = math.sin(theta)

    Id = I_alpha*c + I_beta*s
    Iq = -I_alpha*s + I_beta*c
    return Id, Iq


def inv_park_currents(Id, Iq, theta):
    """
    Inverse Park transform for currents (dq -> alpha-beta).

      I_alpha = Id*cos(theta) - Iq*sin(theta)
      I_beta  = Id*sin(theta) + Iq*cos(theta)

    Used to reconstruct phase currents for plotting from dq state variables.
    """
    c = math.cos(theta)
    s = math.sin(theta)
    I_alpha = Id*c - Iq*s
    I_beta = Id*s + Iq*c
    return I_alpha, I_beta


def inv_clarke(I_alpha, I_beta):
    """
    Inverse Clarke transform (alpha-beta -> abc) assuming balanced three-phase system.

      Ia = I_alpha
      Ib = -0.5*I_alpha + (sqrt(3)/2)*I_beta
      Ic = -0.5*I_alpha - (sqrt(3)/2)*I_beta

    Used to reconstruct phase currents for plotting.
    """
    Ia = I_alpha
    Ib = -0.5*I_alpha + (math.sqrt(3)/2)*I_beta
    Ic = -0.5*I_alpha - (math.sqrt(3)/2)*I_beta
    return Ia, Ib, Ic


# =============================================================================
# PMSM dq electrical plant (state update)
# =============================================================================
def current_calculation(vd, vq, Id, Iq, omega_e):
    """
    PMSM dq current dynamics + electromagnetic torque.

    Electrical model:
      dId/dt = (vd - Rs*Id + omega_e*Lq*Iq) / Ld
      dIq/dt = (vq - Rs*Iq - omega_e*(Ld*Id + lamda_m)) / Lq

    Torque model (IPMSM general form):
      Te = (3/2)*p*( lamda_m*Iq + (Ld - Lq)*Id*Iq )

    Euler integration:
      Id(k+1) = Id(k) + dId/dt * dt
      Iq(k+1) = Iq(k) + dIq/dt * dt
    """
    dI_d_dt = (vd - Rs*Id + omega_e*Lq*Iq) / Ld
    dI_q_dt = (vq - Rs*Iq - omega_e*(Ld*Id + lamda_m)) / Lq

    Torque = 1.5 * p * (lamda_m*Iq + (Ld - Lq)*Id*Iq)

    Id = Id + dI_d_dt * dt
    Iq = Iq + dI_q_dt * dt

    return Id, Iq, Torque


# =============================================================================
# Controllers
# =============================================================================
def speed_controller(omega_ref, omega_act):
    """
    Outer-loop PI speed controller:
      error = omega_ref - omega_act
      Iq_ref = Kp_s*error + Ki_s*integral(error)

    - Iq_ref is limited to +/- Imax (current limit).
    - Id_ref is set to 0 (no field-weakening / no MTPA in this simple model).
    """
    global integral_error
    Imax = 300  # A (current limit)

    error = omega_ref - omega_act

    # Near-standstill guard: prevents integrator windup when ref and speed ~ 0
    if omega_ref < 0.5 and abs(omega_act) < 0.5:
        integral_error = 0.0
        return 0.0, 0.0

    # PI control output (Iq reference)
    Iq_ref = Kp_s*error + Ki_s*integral_error

    # Saturate commanded current
    Iq_ref = max(-Imax, min(Imax, Iq_ref))

    # Simple anti-windup: only integrate when not at current limit
    if abs(Iq_ref) < Imax:
        integral_error += error * dt

    Id_ref = 0.0
    return Id_ref, Iq_ref


def pi_current_controller(Id, Iq, Id_ref, Iq_ref, omega_e, Kp_c, Ki_c, Ld, Lq):
    """
    Inner-loop dq current PI controller with decoupling and voltage saturation.

    PI (before decoupling):
      vd_pi = Kp_c*(Id_ref - Id) + Ki_c*integral_Id
      vq_pi = Kp_c*(Iq_ref - Iq) + Ki_c*integral_Iq

    Decoupling / feedforward terms (compensate cross-coupling + back-EMF):
      vd = vd_pi - omega_e*Lq*Iq
      vq = vq_pi + omega_e*(Ld*Id + lamda_m)

    Voltage limit:
      magnitude(vd,vq) <= Vdc/sqrt(3)
    (SVPWM linear region)

    Anti-windup:
      integrators update only when the voltage command is NOT saturated.
    """
    global integral_Id, integral_Iq

    # Current errors
    e_d = Id_ref - Id
    e_q = Iq_ref - Iq

    # PI outputs (voltage commands prior to decoupling)
    vd_pi = Kp_c * e_d + Ki_c * integral_Id
    vq_pi = Kp_c * e_q + Ki_c * integral_Iq

    # Decoupling / feedforward compensation
    vd = vd_pi - omega_e * Lq * Iq
    vq = vq_pi + omega_e * (Ld * Id + lamda_m)

    # Vector voltage limit (SVPWM linear region)
    Vmag = math.sqrt(vd*vd + vq*vq)

    if Vmag > Vmax:
        scale = Vmax / (Vmag + 1e-12)   # avoid divide-by-zero
        vd_sat = vd * scale
        vq_sat = vq * scale
        saturated = True
    else:
        vd_sat = vd
        vq_sat = vq
        saturated = False

    # Anti-windup: integrate only when not saturated
    if not saturated:
        integral_Id += e_d * dt
        integral_Iq += e_q * dt

    return vd_sat, vq_sat


# =============================================================================
# Mechanical plant and electrical angle update
# =============================================================================
def mechanics(Torque, omega_m, Tload=0.0):
    """
    Mechanical dynamics:
      J*dω/dt = Te - Tload - B*ω - Tf*sign(ω)

    Coulomb friction is disabled near zero speed to avoid chatter.
    """
    # Avoid Coulomb friction sign-chatter near zero speed
    if abs(omega_m) < 1e-3:
        Tf_term = 0.0
    else:
        Tf_term = Tf * math.copysign(1.0, omega_m)

    domega_dt = (Torque - Tload - B*omega_m - Tf_term) / J
    omega_m = omega_m + domega_dt * dt
    return omega_m


def angle_calc(theta, omega_m):
    """
    Update electrical angle:
      omega_e = p * omega_m
      theta(k+1) = wrap(theta(k) + omega_e*dt) to [0, 2*pi)
    """
    omega_e = p * omega_m
    theta = (theta + omega_e*dt) % (2*math.pi)
    return theta, omega_e


# =============================================================================
# Simulation loop
# =============================================================================
t = 0.0
Id = 0.0
Iq = 0.0
omega_m = 0.0
theta = 0.0

# Logging arrays
time_vector = []
omega_rps_actual_vector = []
omega_rps_ref_vector = []
actual_torque = []
Ia_vector, Ib_vector, Ic_vector = [], [], []

while t < sim_time:

    # Speed reference profile (rad/s)
    # 0–2s: 0 rad/s (standstill)
    # >2s: 500 rad/s step
    if t < 2.0:
        omega_ref = 0.0
    else:
        omega_ref = 500.0

    # Electrical angle update (needs mechanical speed)
    theta, omega_e = angle_calc(theta, omega_m)

    # Speed loop -> current references
    Id_ref, Iq_ref = speed_controller(omega_ref, omega_m)

    # Current loop -> dq voltage commands
    vd, vq = pi_current_controller(Id, Iq, Id_ref, Iq_ref, omega_e, Kp_c, Ki_c, Ld, Lq)

    # Electrical plant update -> Id/Iq and torque
    Id, Iq, Torque = current_calculation(vd, vq, Id, Iq, omega_e)

    # Reconstruct abc currents for plotting only
    I_alpha, I_beta = inv_park_currents(Id, Iq, theta)
    Ia, Ib, Ic = inv_clarke(I_alpha, I_beta)

    # Mechanical plant update -> omega_m
    omega_m = mechanics(Torque, omega_m)

    # Log signals
    time_vector.append(t)
    omega_rps_actual_vector.append(omega_m)
    omega_rps_ref_vector.append(omega_ref)
    actual_torque.append(Torque)
    Ia_vector.append(Ia)
    Ib_vector.append(Ib)
    Ic_vector.append(Ic)

    t += dt


# =============================================================================
# Plotting
# =============================================================================
plt.figure()
plt.plot(time_vector, omega_rps_ref_vector, label="omega_ref")
plt.plot(time_vector, omega_rps_actual_vector, label="omega_actual")
plt.xlabel("Time (s)")
plt.ylabel("Speed (rad/s)")
plt.legend()
plt.grid(True)

plt.figure()
plt.plot(time_vector, actual_torque, label="Torque (Nm)")
plt.xlabel("Time (s)")
plt.ylabel("Torque (Nm)")
plt.legend()
plt.grid(True)

plt.figure()
plt.plot(time_vector, Ia_vector, label="Current Phase A (A)")
plt.plot(time_vector, Ib_vector, label="Current Phase B (A)")
plt.plot(time_vector, Ic_vector, label="Current Phase C (A)")
plt.xlabel("Time (s)")
plt.ylabel("Current (A)")
plt.legend()
plt.grid(True)

plt.show()
