import pytest

from goapauto.models.caching import SensorReport, Staleness
from goapauto.models.sensors import (
    Sensor,
    SensorManager,
    _asense_report,
    _asense_values,
    _live_report,
)
from goapauto.models.worldstate import WorldState


class ConcreteSensor(Sensor):
    def sense(self):
        return {"sensed_value": 42}


class TestSensors:
    def test_default_constructor(self):
        """Test SensorManager default constructor with no sensors."""
        manager = SensorManager()
        assert manager.sensors == []
        assert manager.update_state(WorldState()) is not None

    def test_add_sensor(self):
        """Test adding a sensor after construction."""
        manager = SensorManager()
        sensor = ConcreteSensor()
        manager.add_sensor(sensor)
        assert manager.sensors == [sensor]

    def test_sensor_integration(self):
        """Test that data flows from sensor to state."""
        sensor = ConcreteSensor()
        state = WorldState(sensed_value=0)

        manager = SensorManager(sensors=[sensor])
        manager.update_state(state)

        assert state.sensed_value == 42

    def test_multiple_sensors(self, mocker):
        """Test aggregation from multiple sensors."""
        s1 = mocker.Mock(spec=Sensor)
        s1.sense.return_value = {"a": 1}

        s2 = mocker.Mock(spec=Sensor)
        s2.sense.return_value = {"b": 2}

        manager = SensorManager(sensors=[s1, s2])
        state = WorldState()

        manager.update_state(state)
        assert state.a == 1
        assert state.b == 2

    def test_sensor_error_propagates(self, mocker):
        """Test that a failing sensor raises instead of being skipped."""
        bad_sensor = mocker.Mock(spec=Sensor)
        bad_sensor.sense.side_effect = Exception("Boom")

        good_sensor = mocker.Mock(spec=Sensor)
        good_sensor.sense.return_value = {"ok": True}

        manager = SensorManager(sensors=[bad_sensor, good_sensor])
        state = WorldState()

        with pytest.raises(Exception, match="Boom"):
            manager.update_state(state)


class TestSensorManagerInit:
    def test_init_does_not_mutate_sensors_list(self, sensor_mock):
        """SensorManager copies the sensors list; add_sensor won't touch the caller's."""
        sensors = [sensor_mock]
        manager = SensorManager(sensors=sensors)
        manager.add_sensor(sensor_mock)
        assert len(sensors) == 1
        assert len(manager.sensors) == 2


class TestSensorDefaults:
    """Tests for Sensor base class default implementations."""

    def test_sense_detailed_default(self):
        """Default sense_detailed synthesizes FRESH report from sense()."""
        sensor = ConcreteSensor()
        report = sensor.sense_detailed()
        assert isinstance(report, SensorReport)
        assert report.values == {"sensed_value": 42}
        for meta in report.meta.values():
            assert meta.staleness == Staleness.FRESH
            assert meta.age_seconds == 0.0

    def test_health_default(self):
        """Default health returns FRESH for plain sensors."""
        sensor = ConcreteSensor()
        health = sensor.health()
        assert health.status == "fresh"
        assert health.error is None

    def test_diagnostics_default(self):
        """Default diagnostics returns empty dict."""
        sensor = ConcreteSensor()
        assert sensor.diagnostics() == {}

    def test_last_report_default(self):
        """Default last_report returns None."""
        sensor = ConcreteSensor()
        assert sensor.last_report() is None

    def test_asense_default(self):
        """Default asense runs sense() inline."""
        import asyncio

        sensor = ConcreteSensor()
        result = asyncio.run(sensor.asense())
        assert result == {"sensed_value": 42}

    def test_asense_detailed_default(self):
        """Default asense_detailed runs sense_detailed inline."""
        import asyncio

        sensor = ConcreteSensor()
        report = asyncio.run(sensor.asense_detailed())
        assert isinstance(report, SensorReport)
        assert report.values == {"sensed_value": 42}


class TestLiveReport:
    """Tests for _live_report helper."""

    def test_live_report_creates_fresh_meta(self):
        sensor = ConcreteSensor()
        sensor.name = "test-sensor"
        values = {"a": 1, "b": 2}
        report = _live_report(sensor, values)
        assert isinstance(report, SensorReport)
        assert report.values == {"a": 1, "b": 2}
        assert report.sensor == "test-sensor"
        for meta in report.meta.values():
            assert meta.staleness == Staleness.FRESH
            assert meta.age_seconds == 0.0
            assert meta.source == "test-sensor"


class TestAsyncHelpers:
    """Tests for async helper functions."""

    async def test_asense_values_with_asense(self):
        """_asense_values calls asense when present."""

        class AsyncSensor:
            name = "test"

            async def asense(self):
                return {"async": True}

        sensor = AsyncSensor()
        result = await _asense_values(sensor)
        assert result == {"async": True}

    async def test_asense_values_fallback_to_sense(self):
        """_asense_values falls back to sense() when asense missing."""

        class SyncOnlySensor:
            def sense(self):
                return {"sync": True}

        sensor = SyncOnlySensor()
        result = await _asense_values(sensor)
        assert result == {"sync": True}

    async def test_asense_values_neither_raises_type_error(self):
        """_asense_values raises TypeError when neither asense nor sense."""
        with pytest.raises(
            TypeError, match="implements neither asense\\(\\) nor sense\\(\\)"
        ):
            await _asense_values(object())

    async def test_asense_report_with_asense_detailed(self):
        """_asense_report calls asense_detailed when present."""

        class SensorWithAsyncDetailed:
            name = "test"

            async def asense_detailed(self):
                from goapauto.models.caching import SensorReport

                return SensorReport(values={"detailed": True}, meta={}, sensor="test")

        sensor = SensorWithAsyncDetailed()
        report = await _asense_report(sensor)
        assert report.values == {"detailed": True}

    async def test_asense_report_with_asense(self):
        """_asense_report uses asense when asense_detailed missing."""

        class SensorWithAsense:
            name = "test"

            async def asense(self):
                return {"async": True}

        sensor = SensorWithAsense()
        report = await _asense_report(sensor)
        assert report.values == {"async": True}

    async def test_asense_report_with_sense_detailed(self):
        """_asense_report uses sense_detailed when async methods missing."""

        class SensorWithSyncDetailed:
            name = "test"

            def sense_detailed(self):
                from goapauto.models.caching import SensorReport

                return SensorReport(values={"sync": True}, meta={}, sensor="test")

        sensor = SensorWithSyncDetailed()
        report = await _asense_report(sensor)
        assert report.values == {"sync": True}

    async def test_asense_report_with_sense(self):
        """_asense_report falls back to sense when no async/detailed methods."""

        class SensorWithSense:
            name = "test"

            def sense(self):
                return {"sync": True}

        sensor = SensorWithSense()
        report = await _asense_report(sensor)
        assert report.values == {"sync": True}

    async def test_asense_report_neither_raises_type_error(self):
        """_asense_report raises TypeError when no methods available."""
        with pytest.raises(
            TypeError, match="implements neither asense\\(\\) nor sense\\(\\)"
        ):
            await _asense_report(object())
