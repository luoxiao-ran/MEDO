function [best_x, best_f] = MEDO_JAGUAR(obj_func, dim, lb, ub, popsize, max_iter, params, const)
% MEDO: Maxwell's equations derived optimization algorithm
%   [best_x, best_f] = MEDO(obj_func, dim, lb, ub, popsize, max_iter, params)
%
% Inputs:
%   obj_func: objective function handle, receives a 1 x dim vector, returns scalar
%   dim     : dimensionality of the problem
%   lb      : 1 x dim vector, lower bounds
%   ub      : 1 x dim vector, upper bounds
%   popsize : population size (number of individuals)
%   max_iter: maximum number of iterations
%   params  : struct with fields:
%             g_abs  : |g|, gravity acceleration
%             B0     : magnetic flux density
%             rhoS   : ρSbar, mass per unit length of slide bar
%             R1     : resistance of main branch
%             L2     : loop inductance of current loop 1
%   const   : struct with fields (optional):
%             const1 : default 0.1
%             const2 : default 0.1
%             threshold : convergence threshold on position change (default 1e-6)
%             delta  : perturbation for gradient computation (default 1e-6)
%
% Outputs:
%   best_x : best solution found
%   best_f : best objective value
%

% Default constants
if nargin < 8
    const = struct();
end
if ~isfield(const, 'const1')
    const.const1 = 0.1;
end
if ~isfield(const, 'const2')
    const.const2 = 0.1;
end
if ~isfield(const, 'threshold')
    const.threshold = 1e-6;
end
if ~isfield(const, 'delta')
    const.delta = 1e-6;
end

% Extract parameters
g_abs = params.g_abs;
B0    = params.B0;
rhoS  = params.rhoS;
R1    = params.R1;
L2    = params.L2;
const1 = const.const1;
const2 = const.const2;
threshold = const.threshold;
delta = const.delta;

% Initialization
% Random initial positions within bounds
X = lb + (ub - lb) .* rand(popsize, dim);
V = zeros(popsize, dim);   % initial velocity = 0

% Evaluate initial objective values
fX = zeros(popsize, 1);
for i = 1:popsize
    fX(i) = obj_func(X(i, :));
end

% Store previous positions and normalized f values for dS/dt calculation
X_prev = X;
fX_prev = fX;

% Evaluate objective at the lower bound point (used in R3)
f_lb = obj_func(lb);

% Store best solution
[best_f, idx] = min(fX);
best_x = X(idx, :);

% initialize JAGUAR memory H with full‑approximation
H = zeros(popsize, dim);          % gradient memory h_j
for i = 1:popsize
    for d = 1:dim
        x_plus = X(i, :);  
        x_plus(d) = X(i, d) + delta;
        if x_plus(d) > ub(d) 
            x_plus(d) = ub(d); 
        end
        f_plus = obj_func(x_plus);

        x_minus = X(i, :); 
        x_minus(d) = X(i, d) - delta;
        if x_minus(d) < lb(d)
            x_minus(d) = lb(d); 
        end
        f_minus = obj_func(x_minus);

        H(i, d) = (f_plus - f_minus) / (2 * delta);   % gradient component
    end
end

% Loop over iterations
for iter = 1:max_iter
    % Normalize objective values by the maximum value of the current population
    f_max = max(fX);
    if f_max == 0
        f_max = 1; % avoid division by zero
    end
    f_norm = fX / f_max;
    f_prev_norm = fX_prev / f_max;
    f_lb_norm = f_lb / f_max;

    % Compute gradients using central difference for all individuals and dimensions
    % u = -grad f(x)
    for j = 1:popsize
        % randomly pick a coordinate
        i_coord = randi(dim);

        % evaluate f(x ± tau e_i) with boundary clipping
        x_plus = X(j, :);  
        x_plus(i_coord) = X(j, i_coord) + delta;
        if x_plus(i_coord) > ub(i_coord) 
            x_plus(i_coord) = ub(i_coord); 
        end
        f_plus = obj_func(x_plus);

        x_minus = X(j, :); 
        x_minus(i_coord) = X(j, i_coord) - delta;
        if x_minus(i_coord) < lb(i_coord) 
            x_minus(i_coord) = lb(i_coord); 
        end
        f_minus = obj_func(x_minus);

        delta_i = (f_plus - f_minus) / (2 * delta);

        % JAGUAR memory update: h = h - <h, e_i> e_i + delta_i e_i
        H(j, i_coord) = delta_i;
    end
    % use H as negative gradient estimator: u = -∇f(x) ≈ -H
    U = -H;      

    % Prepare new positions and velocities
    X_new = X;
    V_new = V;

    % Update each dimension independently
    for d = 1:dim
        % Collect current positions and normalized f values for dimension d
        x_cur_d = X(:, d);
        f_cur_norm = f_norm;

        % Sort individuals by position in dimension d (ascending)
        [x_sorted, sort_idx] = sort(x_cur_d);
        f_sorted = f_cur_norm(sort_idx);

        % Compute L3 (loop inductance of loop 2) using Eq. (16)
        L3 = const2;
        for j = 1:(popsize - 1)
            term = ( (1 - f_sorted(j)) + (1 - f_sorted(j+1)) ) * (x_sorted(j+1) - x_sorted(j)) / 2;
            L3 = L3 + term;
        end

        % For each individual compute new velocity and position
        for i = 1:popsize
            x_cur = X(i, d);
            f_cur_norm_i = f_norm(i);
            f_prev_norm_i = f_prev_norm(i);
            x_prev = X_prev(i, d);
            v_cur = V(i, d);
            u = U(i, d);

            % dS/dt using Eq. (17) with historical position
            % dt=1 assumed, area change trapezoid approximation
            dS_dt = ( (1 - f_cur_norm_i) + (1 - f_prev_norm_i) ) * (x_cur - x_prev) / 2;

            % R3 using Eq. (15)
            % f(lb) is the normalized objective at lower bound vector
            R3 = const1 + (1 - f_cur_norm_i) + sqrt( (x_cur - lb(d))^2 + (f_cur_norm_i - f_lb_norm)^2 );

            % Z2 and Z3 (assuming R2 = 0, Z_L2 = L2, Z_L3 = L3)
            Z2 = L2;
            Z3 = R3 + L3;

            % Total impedance Eq. (5)
            Z_total = R1 + (Z2 * Z3) / (Z2 + Z3);

            % Current i3 on slide bar Eq. (14)
            i3 = ( (u / Z_total) * Z2 + B0 * dS_dt ) / (Z2 + Z3);

            % Velocity update Eq. (22), iter is current iteration number
            v_new = -g_abs * iter * v_cur + ( (B0 / rhoS) * i3 - x_prev ) * iter;

            % Position update Eq. (21) with Delta t = 1
            x_new = x_cur + v_new;

            % Boundary check (projection)
            if x_new < lb(d)
                x_new = lb(d);
                v_new = 0;
            elseif x_new > ub(d)
                x_new = ub(d);
                v_new = 0;
            end

            X_new(i, d) = x_new;
            V_new(i, d) = v_new;
        end
    end

    % Evaluate new population
    fX_new = zeros(popsize, 1);
    for i = 1:popsize
        fX_new(i) = obj_func(X_new(i, :));
    end

    % Update best
    [min_f_new, min_idx] = min(fX_new);
    if min_f_new < best_f
        best_f = min_f_new;
        best_x = X_new(min_idx, :);
    end

    % Convergence check: maximum position change
    if max(max(abs(X_new - X))) < threshold
        break;
    end

    % Shift to next iteration
    X_prev = X;
    fX_prev = fX;
    X = X_new;
    V = V_new;
    fX = fX_new;
end
end