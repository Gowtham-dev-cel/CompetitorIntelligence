.PHONY: up down build start stop test logs rebuild

up:
	docker compose up -d

down:
	docker compose down

build:
	docker compose build

start:
	docker compose up -d app worker

stop:
	docker compose stop

test:
	docker compose run --rm app pytest tests -v

logs:
	docker compose logs -f

rebuild:
	docker compose down && docker compose build --no-cache && docker compose up -d

shell:
	docker compose exec app bash

worker-shell:
	docker compose exec worker bash
