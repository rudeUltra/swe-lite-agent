-- Memory of past solved bugs. __TABLE__ and __DIM__ are filled in by rag/store.py
-- (the vector size must match the configured embedding model).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS __TABLE__ (
  id                BIGSERIAL PRIMARY KEY,
  instance_id       TEXT NOT NULL,          -- the task this memory came from
  source            TEXT NOT NULL,          -- dummy | siblings | fresh | ...
  run_id            TEXT NOT NULL,
  trial             INT NOT NULL DEFAULT 0,
  attempt           INT NOT NULL DEFAULT 0, -- retries in the real-use workflow (Milestone 8)
  repo              TEXT NOT NULL,
  problem_statement TEXT NOT NULL,
  patch             TEXT NOT NULL,          -- the agent's verified diff
  summary           TEXT NOT NULL,          -- LLM-written: bug / root cause / fix
  files_changed     TEXT[] NOT NULL DEFAULT '{}',
  resolved          BOOLEAN,                -- by tests; NULL = no test could verify
  review            TEXT,                   -- human review (Milestone 8): approved / rejected
  steps             INT NOT NULL,
  cost_usd          DOUBLE PRECISION NOT NULL,
  trajectory_path   TEXT NOT NULL,
  embedding_model   TEXT NOT NULL,          -- vectors from different models never mix
  created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
  embedding         vector(__DIM__) NOT NULL,
  tsv               tsvector GENERATED ALWAYS AS (
                      to_tsvector('english', problem_statement || ' ' || summary)
                    ) STORED,
  UNIQUE (run_id, instance_id, trial, attempt)
);

-- Approximate nearest neighbours by cosine distance (the `<=>` operator).
CREATE INDEX IF NOT EXISTS __TABLE___embedding_idx
  ON __TABLE__ USING hnsw (embedding vector_cosine_ops);
-- Full-text search (the `@@` operator).
CREATE INDEX IF NOT EXISTS __TABLE___tsv_idx ON __TABLE__ USING gin (tsv);
-- Leakage filter: "only memories created before ...".
CREATE INDEX IF NOT EXISTS __TABLE___created_idx ON __TABLE__ (created_at);
