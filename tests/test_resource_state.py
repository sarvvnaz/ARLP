from simulation.state import ResourceRuntimeState


def test_resource_starts_free():
    resource = ResourceRuntimeState(resource_id=1)
    assert resource.free
    assert resource.holder is None
    assert list(resource.wait_queue) == []


def test_resource_queue_is_fifo():
    resource = ResourceRuntimeState(resource_id=1)
    a, b, c = object(), object(), object()
    resource.wait_queue.append(a)
    resource.wait_queue.append(b)
    resource.wait_queue.append(c)
    assert resource.wait_queue.popleft() is a
    assert resource.wait_queue.popleft() is b
    assert resource.wait_queue.popleft() is c
