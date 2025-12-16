.PHONY: setup install-deps download-models build generate generate-all up down logs clean webui help

# Configuration
AI_MODEL_DIR := $(HOME)/ai-models/stable-diffusion
DOCKER_COMPOSE := docker compose

# Default values
INPUT ?=
FORMAT ?= separate
TRIGGER ?=
SEED ?= 42
STEPS ?= 50

help:
	@echo "CharacterGen Docker - Multi-view image generation"
	@echo ""
	@echo "Usage:"
	@echo "  make setup            - Create directories and symbolic links"
	@echo "  make install-deps     - Install required dependencies (huggingface_hub)"
	@echo "  make download-models  - Download CharacterGen models from HuggingFace"
	@echo "  make build            - Build Docker image"
	@echo "  make generate INPUT=image.png [FORMAT=separate|tile] [TRIGGER=name] [SEED=42] [STEPS=50]"
	@echo "                        - Generate multi-view images from single image"
	@echo "  make generate-all [FORMAT=separate|tile] [SEED=42] [STEPS=50]"
	@echo "                        - Process all images in input/"
	@echo "  make webui            - Start Gradio WebUI (http://localhost:7860)"
	@echo "  make up               - Start container (interactive mode)"
	@echo "  make down             - Stop container"
	@echo "  make logs             - Show logs"
	@echo "  make clean            - Cleanup generated files"
	@echo ""
	@echo "Examples:"
	@echo "  make generate INPUT=mychar.png"
	@echo "  make generate INPUT=mychar.png FORMAT=tile"
	@echo "  make generate INPUT=mychar.png TRIGGER=mycharacter"

setup:
	@echo "Creating shared model directories..."
	mkdir -p $(AI_MODEL_DIR)/charactergen/2D_Stage
	mkdir -p $(AI_MODEL_DIR)/charactergen/3D_Stage
	@echo "Creating project directories..."
	mkdir -p input output scripts
	touch input/.gitkeep output/.gitkeep
	@echo "Creating symbolic link to models..."
	ln -sfn $(AI_MODEL_DIR) models
	@echo "Setup complete!"
	@echo ""
	@echo "Next steps:"
	@echo "  1. make download-models"
	@echo "  2. make build"

install-deps:
	@echo "Checking and installing dependencies..."
	@(which hf > /dev/null 2>&1 || test -x $(HOME)/.local/bin/hf) || (echo "Installing huggingface_hub..." && pipx install huggingface_hub)
	@echo "Dependencies ready!"

download-models: install-deps
	@echo "Downloading CharacterGen 2D Stage models..."
	$(HOME)/.local/bin/hf download zjpshadow/CharacterGen \
		--include "2D_Stage/*" \
		--local-dir $(AI_MODEL_DIR)/charactergen/
	@echo ""
	@echo "Downloading CharacterGen 3D Stage models (optional, for future use)..."
	$(HOME)/.local/bin/hf download zjpshadow/CharacterGen \
		--include "3D_Stage/*" \
		--local-dir $(AI_MODEL_DIR)/charactergen/
	@echo ""
	@echo "Models downloaded to $(AI_MODEL_DIR)/charactergen/"

build:
	$(DOCKER_COMPOSE) build

generate:
ifndef INPUT
	$(error INPUT is required. Usage: make generate INPUT=image.png)
endif
	$(DOCKER_COMPOSE) run --rm charactergen \
		python /app/scripts/inference_2d.py \
		--input /input/$(INPUT) \
		--output_dir /output \
		--format $(FORMAT) \
		$(if $(TRIGGER),--trigger $(TRIGGER)) \
		--seed $(SEED) \
		--steps $(STEPS)

generate-all:
	$(DOCKER_COMPOSE) run --rm charactergen \
		python /app/scripts/batch_inference_2d.py \
		--input_dir /input \
		--output_dir /output \
		--format $(FORMAT) \
		$(if $(TRIGGER),--trigger $(TRIGGER)) \
		--seed $(SEED) \
		--steps $(STEPS)

webui:
	$(DOCKER_COMPOSE) up webui

up:
	$(DOCKER_COMPOSE) run --rm charactergen bash

down:
	$(DOCKER_COMPOSE) down

logs:
	$(DOCKER_COMPOSE) logs -f

clean:
	@echo "Cleaning output directory..."
	rm -rf output/*
	touch output/.gitkeep
	@echo "Clean complete!"

clean-all: clean
	@echo "Removing Docker images..."
	$(DOCKER_COMPOSE) down --rmi local
	@echo "Clean all complete!"
