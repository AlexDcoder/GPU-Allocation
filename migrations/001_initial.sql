CREATE TABLE experiments (id text PRIMARY KEY, manifest jsonb NOT NULL);
CREATE TABLE policies (id text PRIMARY KEY, experiment_id text NOT NULL REFERENCES experiments(id), artifact text NOT NULL, config jsonb NOT NULL);
CREATE TABLE scenarios (id integer PRIMARY KEY, experiment_id text NOT NULL REFERENCES experiments(id), group_id text NOT NULL, start_time_s bigint NOT NULL, hours integer NOT NULL);
CREATE TABLE simulations (id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, policy_id text NOT NULL REFERENCES policies(id), scenario_id integer NOT NULL REFERENCES scenarios(id), evaluation_quantile numeric NOT NULL, reward_quantile numeric NOT NULL, created_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE trajectories (simulation_id bigint NOT NULL REFERENCES simulations(id) ON DELETE CASCADE, step integer NOT NULL, record jsonb NOT NULL, PRIMARY KEY(simulation_id, step));
CREATE TABLE metrics (simulation_id bigint PRIMARY KEY REFERENCES simulations(id) ON DELETE CASCADE, values jsonb NOT NULL);
