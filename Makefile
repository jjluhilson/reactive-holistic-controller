current_dir = $(shell pwd)

ROS_IP = $(shell hostname -I | awk '{print $$1}')
ROS_PORT = 11311

build-amiga-laptop:
	docker build -t amiga_laptop_image -f docker/Dockerfile .

_run_amiga_laptop_if_not_running:
	@if ! docker ps -a | grep -w amiga_laptop; then $(MAKE) run-amiga-laptop; fi

start-amiga-laptop: _run_amiga_laptop_if_not_running
	echo ${ROS_IP}
	docker exec -t amiga_laptop bash -c "source devel/setup.bash"

stop:
	@docker stop amiga_laptop > /dev/null 2>&1 || true && docker rm amiga_laptop > /dev/null 2>&1 || true

run-amiga-laptop: stop
	xhost +local:root || true
	docker run \
		--rm \
		--detach \
		-e "DISPLAY" \
		-e "QT_X11_NO_MITSHM=1" \
		-e "XAUTHORITY=${XAUTH}" \
		-e ROS_MASTER_URI="http://${ROS_IP}:${ROS_PORT}" \
		-e ROS_IP=$(ROS_IP) \
		-e PYTHONPATH=/root/ros_ws/src/reactive-holistic-controller: \
		--privileged \
		--network host \
		--name amiga_laptop \
		--runtime nvidia \
		-v $(current_dir):/root/ros_ws/src/reactive-holistic-controller \
		-v $(current_dir)/amiga_description:/root/ros_ws/src/amiga_description \
		-t \
		amiga_laptop_image