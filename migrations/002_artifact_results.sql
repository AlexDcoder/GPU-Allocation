CREATE TABLE artifact_results (
  experiment_id text NOT NULL REFERENCES experiments(id),
  source text NOT NULL,
  row_index integer NOT NULL,
  values jsonb NOT NULL,
  PRIMARY KEY (experiment_id, source, row_index)
);
