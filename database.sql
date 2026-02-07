-- Create Database
CREATE DATABASE IF NOT EXISTS stylesense;
USE stylesense;

-- Drop old tables if they exist (optional clean start)
DROP TABLE IF EXISTS history;
DROP TABLE IF EXISTS users;

-- Users Table (for Login/Register)
CREATE TABLE users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(100) UNIQUE NOT NULL,
    password VARCHAR(200) NOT NULL
);

CREATE TABLE history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    skin_tone VARCHAR(50),
    gender VARCHAR(20),
    recommendation TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
);
