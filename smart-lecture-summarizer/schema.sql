-- Optional: the app creates the database and tables automatically on first run.
-- Run this only if you prefer to create them by hand:  mysql -u root -p < schema.sql
CREATE DATABASE IF NOT EXISTS lecture_summarizer CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE lecture_summarizer;

CREATE TABLE IF NOT EXISTS lectures (
  id INT AUTO_INCREMENT PRIMARY KEY,
  title VARCHAR(255) NOT NULL,
  source_type VARCHAR(10) NOT NULL DEFAULT 'audio',
  filename VARCHAR(255),
  language VARCHAR(20),
  duration_sec FLOAT,
  word_count INT DEFAULT 0,
  transcript LONGTEXT,
  summary LONGTEXT,
  status VARCHAR(20) NOT NULL DEFAULT 'processing',
  error_message VARCHAR(500),
  processing_time FLOAT,
  created_at DATETIME NOT NULL,
  updated_at DATETIME NOT NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS questions (
  id INT AUTO_INCREMENT PRIMARY KEY,
  lecture_id INT NOT NULL,
  question TEXT NOT NULL,
  answer TEXT NOT NULL,
  qtype VARCHAR(30) NOT NULL DEFAULT 'explain',
  FOREIGN KEY (lecture_id) REFERENCES lectures(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS benchmarks (
  id INT AUTO_INCREMENT PRIMARY KEY,
  sample_id VARCHAR(80) NOT NULL,
  variant VARCHAR(40) NOT NULL,
  mode VARCHAR(10) NOT NULL,
  wer FLOAT NULL,
  rouge1 FLOAT, rouge2 FLOAT, rouge_l FLOAT,
  keyword_recall FLOAT, question_coverage FLOAT, question_validity FLOAT,
  num_questions INT,
  stt_time FLOAT, nlp_time FLOAT,
  created_at DATETIME NOT NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS chat_messages (
  id INT AUTO_INCREMENT PRIMARY KEY,
  lecture_id INT NOT NULL,
  question TEXT NOT NULL,
  answer LONGTEXT NOT NULL,
  sources LONGTEXT,
  method VARCHAR(20),
  retrieval VARCHAR(20),
  faithfulness FLOAT,
  created_at DATETIME NOT NULL,
  INDEX (lecture_id),
  FOREIGN KEY (lecture_id) REFERENCES lectures(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS rag_benchmarks (
  id INT AUTO_INCREMENT PRIMARY KEY,
  sample_id VARCHAR(80) NOT NULL,
  retrieval VARCHAR(20),
  method VARCHAR(20),
  num_questions INT,
  retrieval_hit FLOAT,
  answer_recall FLOAT,
  faithfulness FLOAT,
  created_at DATETIME NOT NULL
) ENGINE=InnoDB;
