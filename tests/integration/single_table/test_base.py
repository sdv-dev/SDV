import datetime
import importlib.metadata
import json
import re
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from rdt.transformers import AnonymizedFaker, FloatFormatter, RegexGenerator, UniformEncoder

from sdv import version
from sdv.cag import FixedCombinations, Inequality
from sdv.datasets.demo import download_demo
from sdv.errors import InvalidDataError, SamplingError, VersionError
from sdv.metadata.metadata import Metadata
from sdv.sampling import Condition
from sdv.single_table import (
    CopulaGANSynthesizer,
    CTGANSynthesizer,
    GaussianCopulaSynthesizer,
    TVAESynthesizer,
)
from sdv.single_table.base import BaseSingleTableSynthesizer
from sdv.utils import load_constraints, load_synthesizer

METADATA = Metadata.load_from_dict({
    'METADATA_SPEC_VERSION': 'SINGLE_TABLE_V2',
    'columns': {
        'column1': {'sdtype': 'numerical'},
        'column2': {'sdtype': 'numerical'},
        'column3': {'sdtype': 'numerical'},
    },
})

SYNTHESIZERS = [
    pytest.param(CTGANSynthesizer(METADATA, epochs=1, enable_gpu=False), id='CTGANSynthesizer'),
    pytest.param(TVAESynthesizer(METADATA, epochs=1, enable_gpu=False), id='TVAESynthesizer'),
    pytest.param(GaussianCopulaSynthesizer(METADATA), id='GaussianCopulaSynthesizer'),
    pytest.param(
        CopulaGANSynthesizer(METADATA, epochs=1, enable_gpu=False), id='CopulaGANSynthesizer'
    ),
]

SYNTHESIZERS_CLASSES = [
    pytest.param(CTGANSynthesizer, id='CTGANSynthesizer'),
    pytest.param(TVAESynthesizer, id='TVAESynthesizer'),
    pytest.param(GaussianCopulaSynthesizer, id='GaussianCopulaSynthesizer'),
    pytest.param(CopulaGANSynthesizer, id='CopulaGANSynthesizer'),
]


@pytest.mark.parametrize('synthesizer', SYNTHESIZERS)
def test_conditional_sampling_graceful_reject_sampling_true_dict(synthesizer):
    data = pd.DataFrame({
        'column1': list(range(100)),
        'column2': list(range(100)),
        'column3': list(range(100)),
    })
    data = {'table': data}

    synthesizer.fit(data)
    conditions = [Condition({'column1': 28, 'column2': 37, 'column3': 93})]

    with pytest.raises(ValueError):  # noqa: PT011
        synthesizer.sample_from_conditions(conditions=conditions)


@pytest.mark.parametrize('synthesizer', SYNTHESIZERS)
def test_conditional_sampling_graceful_reject_sampling_true_dataframe(synthesizer):
    data = pd.DataFrame({
        'column1': list(range(100)),
        'column2': list(range(100)),
        'column3': list(range(100)),
    })
    data = {'table': data}

    synthesizer.fit(data)
    conditions = pd.DataFrame({'column1': [28], 'column2': [37], 'column3': [93]})

    with pytest.raises(ValueError, match='a'):
        synthesizer.sample_remaining_columns(conditions)


def test_sample_from_conditions_with_batch_size():
    """Test the ``sample_from_conditions`` method with a different ``batch_size``.

    If a smaller ``batch_size`` is passed, then the conditions should be broken down into
    batches of that size. If the ``batch_size`` is larger than the condition length, then
    the condition length should be used.

    - Input:
        - Conditions one of length 100 and another of length 10
        - Batch size of length 50

    - Output:
        - Sampled data
    """
    # Setup
    data = pd.DataFrame({
        'column1': list(range(100)),
        'column2': list(range(100)),
        'column3': list(range(100)),
    })
    data = {'table': data}

    metadata = Metadata()
    metadata.add_table('table')
    metadata.add_column('column1', 'table', sdtype='numerical')
    metadata.add_column('column2', 'table', sdtype='numerical')
    metadata.add_column('column3', 'table', sdtype='numerical')

    model = GaussianCopulaSynthesizer(metadata)
    model.fit(data)
    conditions = [Condition({'column1': 10}, num_rows=100), Condition({'column1': 50}, num_rows=10)]

    # Run
    sampled_data = model.sample_from_conditions(conditions, batch_size=50)

    # Assert
    expected = pd.Series([10] * 100 + [50] * 10, name='column1')
    pd.testing.assert_series_equal(sampled_data['table']['column1'], expected)


def test_sample_from_conditions_negative_float():
    """Test it when the condition is a negative float (GH#1161)."""
    # Setup
    data = pd.DataFrame({
        'column1': [-float(i) for i in range(100)],
        'column2': list(range(100)),
        'column3': list(range(100)),
    })
    data = {'table': data}

    metadata = Metadata()
    metadata.add_table('table')
    metadata.add_column('column1', 'table', sdtype='numerical')
    metadata.add_column('column2', 'table', sdtype='numerical')
    metadata.add_column('column3', 'table', sdtype='numerical')

    model = GaussianCopulaSynthesizer(metadata)
    model.fit(data)
    conditions = [
        Condition({'column1': -10.0}, num_rows=100),
        Condition({'column1': -50}, num_rows=10),
    ]

    # Run
    sampled_data = model.sample_from_conditions(conditions)

    # Assert
    expected = pd.Series([-10.0] * 100 + [-50.0] * 10, name='column1')
    pd.testing.assert_series_equal(sampled_data['table']['column1'], expected)


def test_sample_from_conditions_with_nans():
    """Test it correctly samples null values."""
    # Setup
    data, metadata = download_demo(modality='single_table', dataset_name='fake_hotel_guests')
    synthesizer = GaussianCopulaSynthesizer(metadata)
    my_condition = Condition(num_rows=250, column_values={'room_type': None, 'has_rewards': False})

    # Run
    synthesizer.fit(data)
    sample = synthesizer.sample_from_conditions(conditions=[my_condition])

    # Assert
    assert all(sample['fake_hotel_guests']['room_type'].isna())
    assert all(~sample['fake_hotel_guests']['has_rewards'])


def test_sample_remaining_columns_with_nans():
    """Test ``sample_remaining_columns`` with entirely null row."""
    # Setup
    data, metadata = download_demo(modality='single_table', dataset_name='fake_hotel_guests')
    synthesizer = GaussianCopulaSynthesizer(metadata)
    known_columns = pd.DataFrame(
        data={'checkout_date': [None, '29 Dec 2020', None], 'amenities_fee': [5.00, np.nan, None]}
    )

    # Run
    synthesizer.fit(data)
    sample = synthesizer.sample_remaining_columns(known_columns=known_columns)

    # Assert
    expected_columns = pd.DataFrame({
        'checkout_date': [None, '29 Dec 2020', None],
        'amenities_fee': [5.00, np.nan, None],
    })
    pd.testing.assert_frame_equal(
        sample['fake_hotel_guests'][['checkout_date', 'amenities_fee']], expected_columns
    )


def test_sample_keys_are_scrambled():
    """Test that the keys are scrambled in the sampled data."""
    # Setup
    data, metadata = download_demo(modality='single_table', dataset_name='fake_hotel_guests')
    metadata.update_column('guest_email', 'fake_hotel_guests', sdtype='id', regex_format='[A-Z]{3}')
    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(data)

    # Run
    sampled = synthesizer.sample(1000)

    # Assert
    sampled = sampled['fake_hotel_guests']
    ids = sampled['guest_email'].head()
    expected_keys = pd.Series(['AQQ', 'BBI', 'AET', 'AZM', 'AHZ'], name='guest_email')
    pd.testing.assert_series_equal(ids, expected_keys)


def test_multiple_fits():
    """Test the synthesizer refits correctly on new data.

    The synthesizer should refit the formatters and constraints.
    """
    # Setup
    data_1 = pd.DataFrame({
        'city': ['LA', 'SF', 'CHI', 'LA', 'LA'],
        'state': ['CA', 'CA', 'IL', 'CA', 'CA'],
        'measurement': [27.123, 28.756, 26.908, 21.002, 30.987],
    })
    data_2 = pd.DataFrame({
        'city': ['LA', 'LA', 'CHI', 'LA', 'LA'],
        'state': ['CA', 'CA', 'IL', 'CA', 'CA'],
        'measurement': [27.1, 28.7, 26.9, 21.2, 30.9],
    })
    data_1 = {'table': data_1}
    data_2 = {'table': data_2}
    metadata = Metadata()
    metadata.add_table('table')
    metadata.add_column('city', 'table', sdtype='categorical')
    metadata.add_column('state', 'table', sdtype='categorical')
    metadata.add_column('measurement', 'table', sdtype='numerical')
    constraint = FixedCombinations(
        column_names=['city', 'state'],
    )
    model = GaussianCopulaSynthesizer(metadata)
    model.add_constraints([constraint])

    # Run
    model.fit(data_1)
    model.fit(data_2)

    # Assert
    assert ('SF', 'CA') not in model._chained_constraints[0]._combinations_to_ids
    assert model._data_processor.formatters['measurement']._rounding_digits == 1


@pytest.mark.parametrize('synthesizer', SYNTHESIZERS)
def test_sampling(synthesizer):
    """Test that samples are different when ``reset_sampling`` is not called."""
    # Setup
    data = pd.DataFrame({
        'column1': list(range(100)),
        'column2': list(range(100)),
        'column3': list(range(100)),
    })
    data = {'table': data}
    synthesizer.fit(data)

    # Run
    sample_1 = synthesizer.sample(10)
    sample_2 = synthesizer.sample(10, main_table_name='table')

    # Assert
    sample_1 = sample_1['table']
    sample_2 = sample_2['table']
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(sample_1, sample_2)


@pytest.mark.parametrize('synthesizer', SYNTHESIZERS)
def test_sampling_reset_sampling(synthesizer):
    """Test ``sample`` method for each synthesizer using ``reset_sampling``."""
    metadata = Metadata.load_from_dict({
        'METADATA_SPEC_VERSION': 'SINGLE_TABLE_V2',
        'columns': {
            'column1': {'sdtype': 'numerical'},
            'column2': {'sdtype': 'address'},
            'column3': {'sdtype': 'email'},
            'column4': {'sdtype': 'ssn', 'pii': True},
        },
    })
    data = pd.DataFrame({
        'column1': list(range(100)),
        'column2': [str(i) for i in (range(100))],
        'column3': [str(i) for i in (range(100))],
        'column4': [str(i) for i in (range(100))],
    })
    data = {'table': data}

    if isinstance(synthesizer, (CTGANSynthesizer, TVAESynthesizer)):
        synthesizer = synthesizer.__class__(metadata, enable_gpu=False)
    else:
        synthesizer = synthesizer.__class__(metadata)

    synthesizer.fit(data)

    sampled1 = synthesizer.sample(10)['table']
    synthesizer.reset_sampling()
    sampled2 = synthesizer.sample(10)['table']
    pd.testing.assert_frame_equal(sampled1, sampled2)


def test_config_creation_doesnt_raise_error():
    """Test https://github.com/sdv-dev/SDV/issues/1110."""
    # Setup
    test_data = pd.DataFrame({
        'address_col': ['223 Williams Rd', '75 Waltham St', '77 Mass Ave'],
        'numerical_col': [1, 2, 3],
    })
    test_data = {'table': test_data}

    # Run
    test_metadata = Metadata.detect_from_dataframes(test_data)
    test_metadata.update_column(
        table_name='table', column_name='address_col', sdtype='address', pii=False
    )

    synthesizer = GaussianCopulaSynthesizer(test_metadata)
    synthesizer.fit(test_data)


def test_transformers_correctly_auto_assigned():
    """Ensure the correct transformers and parameters are auto assigned to the data."""
    # Setup
    data = pd.DataFrame({
        'primary_key': ['user-000', 'user-001', 'user-002'],
        'pii_col': ['223 Williams Rd', '75 Waltham St', '77 Mass Ave'],
        'numerical_col': [1, 2, 3],
        'categorical_col': ['a', 'b', 'a'],
    })
    data = {'table': data}
    metadata = Metadata.detect_from_dataframes(data)
    metadata.update_column(
        table_name='table', column_name='primary_key', sdtype='id', regex_format='user-[0-9]{3}'
    )
    metadata.set_primary_key('primary_key', 'table')
    metadata.update_column(table_name='table', column_name='pii_col', sdtype='address', pii=True)
    synthesizer = GaussianCopulaSynthesizer(
        metadata, enforce_min_max_values=False, enforce_rounding=False
    )

    # Run
    synthesizer.auto_assign_transformers(data)
    transformers = synthesizer.get_transformers()

    # Assert
    assert isinstance(transformers['numerical_col'], FloatFormatter)
    assert isinstance(transformers['pii_col'], AnonymizedFaker)
    assert isinstance(transformers['primary_key'], RegexGenerator)
    assert isinstance(transformers['categorical_col'], UniformEncoder)

    assert transformers['numerical_col'].missing_value_replacement == 'mean'
    assert transformers['numerical_col'].missing_value_generation == 'random'
    assert transformers['numerical_col'].learn_rounding_scheme is False
    assert transformers['numerical_col'].enforce_min_max_values is False

    assert transformers['pii_col'].provider_name == 'address'
    assert transformers['pii_col'].function_name == 'address'

    assert transformers['primary_key'].regex_format == 'user-[0-9]{3}'
    assert transformers['primary_key'].cardinality_rule == 'unique'


def test_modeling_with_complex_datetimes():
    """Test that models work with datetimes passed as strings or ints with complex format."""
    # Setup
    data = pd.DataFrame(
        data={
            'string_column': [
                '20220902110443000000',
                '20220916230356000000',
                '20220826173917000000',
                '20220826212135000000',
                '20220929111311000000',
            ],
            'int_column': [
                20220902110443000000,
                20220916230356000000,
                20220826173917000000,
                20220826212135000000,
                20220929111311000000,
            ],
        }
    )
    data = {'table': data}

    test_metadata = {
        'columns': {
            'string_column': {'sdtype': 'datetime', 'datetime_format': '%Y%m%d%H%M%S%f'},
            'int_column': {'sdtype': 'datetime', 'datetime_format': '%Y%m%d%H%M%S%f'},
        }
    }

    # Run
    metadata = Metadata.load_from_dict(test_metadata)
    metadata.validate()
    synth = GaussianCopulaSynthesizer(metadata)
    synth.validate(data)
    synth.fit(data)
    sampled = synth.sample(10)

    # Assert
    synth.validate(sampled)


def test_auto_assign_transformers_and_update_with_pii():
    """Ensure the ability to update a transformer with any given ``pii`` sdtype.

    This test is designed to auto-assign the transformers to an updated metadata that contains
    an ``pii`` field set as ``sdtype`` but no ``pii`` in the ``metadata`` itself. This should
    still assign the expected transformer to it.
    """
    # Setup
    data = pd.DataFrame(
        data={
            'id': ['N', 'A', 'K', 'F', 'P'],
            'numerical': [1, 2, 3, 2, 1],
            'name': ['A', 'A', 'B', 'B', 'B'],
        }
    )
    data = {'table': data}

    metadata = Metadata.detect_from_dataframes(data)

    # Run
    metadata.update_column(table_name='table', column_name='id', sdtype='first_name')
    metadata.update_column(table_name='table', column_name='name', sdtype='name')
    metadata.set_primary_key('id', 'table')
    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.auto_assign_transformers(data)

    # Assert
    id_transformer = synthesizer.get_transformers()['id']
    name_transformer = synthesizer.get_transformers()['name']
    assert id_transformer.provider_name == 'person'
    assert id_transformer.function_name == 'first_name'
    assert id_transformer.cardinality_rule == 'unique'

    assert name_transformer.provider_name == 'person'
    assert name_transformer.function_name == 'name'
    assert name_transformer.cardinality_rule is None


def test_refitting_a_model():
    """Test that refitting a model resets the sampling state of the generators."""
    # Setup
    data = pd.DataFrame(
        data={
            'id': [0, 1, 2, 3, 4],
            'numerical': [1, 2, 3, 2, 1],
            'name': ['A', 'A', 'B', 'B', 'B'],
        }
    )
    data = {'table': data}

    metadata = Metadata.detect_from_dataframes(data)
    metadata.update_column(table_name='table', column_name='name', sdtype='name')
    metadata.update_column('id', 'table', sdtype='id')
    metadata.set_primary_key('id', 'table')

    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(data)
    first_sample = synthesizer.sample(10)['table']

    # Run
    synthesizer.fit(data)
    second_sample = synthesizer.sample(10)['table']

    # Assert
    assert all(second_sample['name'] == first_sample['name'])
    assert all(second_sample['id'] == first_sample['id'])


def test_get_info():
    """Test the correct dictionary is returned.

    Check the return dictionary is valid both before and after fitting a synthesizer.
    """
    # Setup
    data = pd.DataFrame({'col': [1, 2, 3]})
    data = {'table': data}
    today = datetime.datetime.today().strftime('%Y-%m-%d')
    metadata = Metadata()
    metadata.add_table('table')
    metadata.add_column('col', 'table', sdtype='numerical')
    synthesizer = GaussianCopulaSynthesizer(metadata)

    # Run
    info = synthesizer.get_info()

    # Assert
    assert info == {
        'class_name': 'GaussianCopulaSynthesizer',
        'creation_date': today,
        'is_fit': False,
        'last_fit_date': None,
        'fitted_sdv_version': None,
    }

    # Run
    synthesizer.fit(data)
    info = synthesizer.get_info()

    # Assert
    version = importlib.metadata.version('sdv')
    assert info == {
        'class_name': 'GaussianCopulaSynthesizer',
        'creation_date': today,
        'is_fit': True,
        'last_fit_date': today,
        'fitted_sdv_version': version,
    }


@pytest.mark.parametrize('synthesizer_class', SYNTHESIZERS_CLASSES)
def test_get_constraints_and_load_constraints(tmp_path, synthesizer_class):
    """Test saving constraints to JSON file."""
    # Setup
    filepath = tmp_path / 'constraints.json'
    _, metadata = download_demo(modality='single_table', dataset_name='fake_hotel_guests')
    inequality_constraint = Inequality(
        low_column_name='checkin_date',
        high_column_name='checkout_date',
    )
    fixed_combinations_constraint = FixedCombinations(column_names=['has_rewards', 'room_type'])
    synthesizer = synthesizer_class(metadata)
    synthesizer.add_constraints([inequality_constraint, fixed_combinations_constraint])
    new_synthesizer = synthesizer_class(metadata)

    # Run
    synthesizer.get_constraints(filepath=filepath)
    constraints = load_constraints(filepath=filepath)
    new_synthesizer.add_constraints(constraints)

    # Assert
    assert [str(constraint) for constraint in synthesizer.get_constraints()] == [
        str(constraint) for constraint in new_synthesizer.get_constraints()
    ]
    assert filepath.exists()
    with open(filepath, 'r') as f:
        saved_constraints = json.load(f)

    assert saved_constraints == [
        {
            'constraint': {
                'constraint_class': 'Inequality',
                'parameters': {
                    'low_column_name': 'checkin_date',
                    'high_column_name': 'checkout_date',
                    'table_name': None,
                    'strict_boundaries': False,
                },
            }
        },
        {
            'constraint': {
                'constraint_class': 'FixedCombinations',
                'parameters': {
                    'column_names': ['has_rewards', 'room_type'],
                    'table_name': None,
                },
            }
        },
    ]


@pytest.mark.parametrize('synthesizer_class', SYNTHESIZERS_CLASSES)
def test_load_constraints_and_add_constraints(tmp_path, synthesizer_class):
    """Test loading constraints from a JSON file and adding them to a synthesizer."""
    # Setup
    filepath = tmp_path / 'constraints.json'
    metadata = Metadata.load_from_dict({
        'tables': {
            'table': {
                'columns': {
                    'low': {'sdtype': 'numerical'},
                    'high': {'sdtype': 'numerical'},
                    'has_rewards': {'sdtype': 'categorical'},
                    'room_type': {'sdtype': 'categorical'},
                },
            },
        },
    })
    inequality_constraint = Inequality(
        low_column_name='low',
        high_column_name='high',
    )
    fixed_combinations_constraint = FixedCombinations(column_names=['has_rewards', 'room_type'])
    constraints = [inequality_constraint, fixed_combinations_constraint]
    constraints = [c.get_constraint_dict() for c in constraints]
    synthesizer = synthesizer_class(metadata)
    with open(filepath, 'w') as f:
        json.dump(constraints, f)

    # Run
    loaded_constraints = load_constraints(filepath)
    synthesizer.add_constraints(loaded_constraints)

    # Assert
    loaded_constraint_dicts = [c.get_constraint_dict() for c in loaded_constraints]
    synthesizer_constraint_dicts = [c.get_constraint_dict() for c in synthesizer.get_constraints()]
    assert loaded_constraint_dicts == constraints
    assert synthesizer_constraint_dicts == constraints


def test_save_and_load(tmp_path):
    """Test that synthesizers can be saved and loaded properly."""
    # Setup
    metadata = Metadata()
    instance = BaseSingleTableSynthesizer(metadata)
    synthesizer_path = tmp_path / 'synthesizer.pkl'
    instance.save(synthesizer_path)

    # Run
    loaded_instance = load_synthesizer(synthesizer_path)

    # Assert
    assert isinstance(loaded_instance, BaseSingleTableSynthesizer)
    assert loaded_instance.metadata.tables == {}
    assert instance._synthesizer_id == loaded_instance._synthesizer_id


def test_save_and_load_no_id(tmp_path):
    """Test that synthesizers can be saved and loaded properly."""
    # Setup
    metadata = Metadata()
    instance = BaseSingleTableSynthesizer(metadata)
    synthesizer_path = tmp_path / 'synthesizer.pkl'
    delattr(instance, '_synthesizer_id')

    instance.save(synthesizer_path)

    # Run
    loaded_instance = load_synthesizer(synthesizer_path)

    # Assert
    assert isinstance(loaded_instance, BaseSingleTableSynthesizer)

    assert loaded_instance.metadata.tables == {}
    assert hasattr(instance, '_synthesizer_id') is False
    assert hasattr(loaded_instance, '_synthesizer_id') is True
    assert isinstance(loaded_instance._synthesizer_id, str) is True


def test_save_and_load_with_downgraded_version(tmp_path):
    """Test that synthesizers are raising errors if loaded on a downgraded version."""
    # Setup
    metadata = Metadata()
    instance = BaseSingleTableSynthesizer(metadata)
    instance._fitted = True
    instance._fitted_sdv_version = '10.0.0'
    synthesizer_path = tmp_path / 'synthesizer.pkl'
    instance.save(synthesizer_path)

    # Run and Assert
    error_msg = (
        f'You are currently on SDV version {version.community} but this '
        'synthesizer was created on version 10.0.0. '
        'Downgrading your SDV version is not supported.'
    )
    with pytest.raises(VersionError, match=error_msg):
        load_synthesizer(synthesizer_path)


@patch('sdv.single_table.base.BaseSingleTableSynthesizer._fit')
def test_metadata_updated_no_warning(mock__fit, tmp_path):
    """Test scenario where no warning about metadata should be raised.

    Run 1 - The medata is load from a dict without modifications.
    Run 2 - The metadata uses ``detect_from_dataframes`` but is saved to a file
            before defining the syntheiszer.
    Run 3 - The metadata is updated with a new column after the synthesizer
            initialization, but is saved to a file before fitting.
    """
    # Setup
    metadata_from_dict = Metadata().load_from_dict({
        'columns': {
            'col 1': {'sdtype': 'numerical'},
            'col 2': {'sdtype': 'numerical'},
            'col 3': {'sdtype': 'categorical'},
        }
    })
    data = pd.DataFrame({
        'col 1': [1, 2, 3],
        'col 2': [4, 5, 6],
        'col 3': ['a', 'b', 'c'],
    })
    data = {'table': data}

    # Run 1
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter('always')
        instance = BaseSingleTableSynthesizer(metadata_from_dict)
        instance.fit(data)

    # Assert
    assert len(captured_warnings) == 0

    # Run 2
    metadata_detect = Metadata.detect_from_dataframes(data)
    file_name = tmp_path / 'singletable.json'
    metadata_detect.save_to_json(file_name)
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter('always')
        instance = BaseSingleTableSynthesizer(metadata_detect)
        instance.fit(data)

    # Assert
    assert len(captured_warnings) == 0

    # Run 3
    instance = BaseSingleTableSynthesizer(metadata_detect)
    metadata_detect.update_column('col 1', 'table', sdtype='categorical')
    file_name = tmp_path / 'singletable_2.json'
    metadata_detect.save_to_json(file_name)
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter('always')
        instance.fit(data)

    # Assert
    assert len(captured_warnings) == 0


parametrization = [
    ('update_column', {'column_name': 'col 1', 'sdtype': 'categorical'}),
    ('set_primary_key', {'column_name': 'col 1'}),
    (
        'add_column_relationship',
        {'relationship_type': 'address', 'column_names': ['city', 'country']},
    ),
    ('add_alternate_keys', {'column_names': ['col 1', 'col 2']}),
    ('set_sequence_key', {'column_name': 'col 1'}),
    ('add_column', {'column_name': 'col 6', 'sdtype': 'numerical'}),
]


@pytest.mark.parametrize(('method', 'kwargs'), parametrization)
def test_metadata_updated_warning(method, kwargs):
    """Test that modifying metadata without saving it raise a warning.

    The warning should be raised during synthesizer initialization.
    """
    # Setup
    metadata = Metadata().load_from_dict({
        'tables': {
            'table': {
                'columns': {
                    'col 1': {'sdtype': 'id'},
                    'col 2': {'sdtype': 'id'},
                    'col 3': {'sdtype': 'categorical'},
                    'city': {'sdtype': 'city'},
                    'country': {'sdtype': 'country_code'},
                }
            }
        }
    })
    expected_message = re.escape(
        "We strongly recommend saving the metadata using 'save_to_json' for replicability"
        ' in future SDV versions.'
    )

    # Run
    metadata.__getattribute__(method)(**kwargs)
    with pytest.warns(UserWarning, match=expected_message):
        instance = BaseSingleTableSynthesizer(metadata)

    # Assert
    assert instance.metadata.tables['table']._updated is False


def test_fit_raises_version_error():
    """Test that a ``VersionError`` is being raised if the current version is newer."""
    # Setup
    data = pd.DataFrame({
        'col 1': [1, 2, 3],
        'col 2': [4, 5, 6],
        'col 3': ['a', 'b', 'c'],
    })
    data = {'table': data}
    metadata = Metadata.detect_from_dataframes(data)
    instance = BaseSingleTableSynthesizer(metadata)
    instance._fitted_sdv_version = '1.0.0'

    # Run and Assert
    expected_message = (
        f'You are currently on SDV version {version.community} but this synthesizer was created on '
        'version 1.0.0. Fitting this synthesizer again is not supported. Please create a new '
        'synthesizer.'
    )
    with pytest.raises(VersionError, match=expected_message):
        instance.fit(data)


@pytest.mark.parametrize('synthesizer_class', SYNTHESIZERS_CLASSES)
def test_fit_and_sample_numerical_col_names(synthesizer_class):
    """Test fitting/sampling when column names are integers"""
    # Setup
    num_rows = 50
    num_cols = 10
    values = {i: np.random.randint(0, 100, size=num_rows) for i in range(num_cols)}
    data = {'table': pd.DataFrame(values)}
    metadata = Metadata()
    metadata_dict = {'columns': {}}
    for i in range(num_cols):
        metadata_dict['columns'][i] = {'sdtype': 'numerical'}
    metadata = Metadata.load_from_dict(metadata_dict)

    # Run
    synth = synthesizer_class(metadata)
    synth.fit(data)
    sample_1 = synth.sample(10)['table']
    sample_2 = synth.sample(10)['table']

    assert sample_1.columns.tolist() == data['table'].columns.tolist()
    assert sample_2.columns.tolist() == data['table'].columns.tolist()

    # Assert
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(sample_1, sample_2)


@pytest.mark.parametrize('synthesizer', SYNTHESIZERS)
def test_sample_not_fitted(synthesizer):
    """Test that a synthesizer raises an error when trying to sample without fitting."""
    # Setup
    metadata = Metadata.load_from_dict({
        'columns': {
            'column1': {'sdtype': 'numerical'},
        }
    })
    synthesizer = synthesizer.__class__(metadata)
    expected_message = re.escape(
        'This synthesizer has not been fitted. Please fit your synthesizer first before'
        ' sampling synthetic data.'
    )

    # Run and Assert
    with pytest.raises(SamplingError, match=expected_message):
        synthesizer.sample(10)


@pytest.mark.parametrize('synthesizer_class', SYNTHESIZERS_CLASSES)
def test_detect_from_dataframe_numerical_col(synthesizer_class):
    """Test that metadata detection of integer columns work."""
    # Setup
    data = pd.DataFrame({
        1: [1, 2, 3],
        2: [4, 5, 6],
        3: ['a', 'b', 'c'],
    })
    data = {'table': data}

    # Run
    metadata = Metadata.detect_from_dataframes(data)
    instance = synthesizer_class(metadata)
    instance.fit(data)
    sample = instance.sample(5)['table']

    # Assert
    assert sample.columns.tolist() == data['table'].columns.tolist()


REGEXES = ['[0-9]{3,4}', '0HQ-[a-z]', '0+', r'\d', r'\d{1,5}', r'\w']


@pytest.mark.parametrize('regex', REGEXES)
@pytest.mark.parametrize('synthesizer_class', SYNTHESIZERS_CLASSES)
def test_fit_int_primary_key_regex_includes_zero(synthesizer_class, regex):
    """Test that sdv errors if the primary key has a regex, is an int, and can start with 0."""
    # Setup
    data = pd.DataFrame({
        'a': [1, 2, 3],
        'b': [4, 5, 6],
        'c': ['a', 'b', 'c'],
    })
    data = {'table': data}
    metadata = Metadata.detect_from_dataframes(data)
    metadata.update_column('a', sdtype='id', regex_format=regex)
    metadata.set_primary_key('a')

    # Run and Assert
    instance = synthesizer_class(metadata)
    message = (
        'Primary key column "a" is stored as an int but the Regex allows it to start with "0". '
        'Please remove the Regex or update it to correspond to valid ints.'
    )
    with pytest.raises(InvalidDataError, match=message):
        instance.fit(data)


@patch('sdv.single_table.base.warnings')
def test_update_transformers(warning_mock):
    """Test the proper warning is raised."""
    # Setup
    data, metadata = download_demo(modality='single_table', dataset_name='fake_hotel_guests')

    # Run
    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.auto_assign_transformers(data)
    synthesizer.update_transformers({'amenities_fee': FloatFormatter(learn_rounding_scheme=False)})

    # Assert
    warning_mock.warn.assert_called_once_with(
        "Unable to turn off rounding scheme for column(s) ['amenities_fee'], because the overall "
        "synthesizer is enforcing rounding. We recommend setting the synthesizer's "
        "'enforce_rounding' parameter to False."
    )


def test_sample_not_fitted_raises_error():
    """Test that ``sample`` raises SamplingError when synthesizer is not fitted."""
    # Setup
    expected_message = re.escape(
        'This synthesizer has not been fitted. Please fit your synthesizer first before'
        ' sampling synthetic data.'
    )

    # Run and Assert
    with pytest.raises(SamplingError, match=expected_message):
        GaussianCopulaSynthesizer(METADATA).sample(num_rows=10)


def test_sample_from_conditions_not_fitted_raises_error():
    """Test that ``sample_from_conditions`` raises SamplingError when synthesizer is not fitted."""
    # Setup
    conditions = [Condition({'column1': 1, 'column2': 2})]
    expected_message = re.escape(
        'This synthesizer has not been fitted. Please fit your synthesizer first before'
        ' sampling synthetic data.'
    )

    # Run and Assert
    with pytest.raises(SamplingError, match=expected_message):
        GaussianCopulaSynthesizer(METADATA).sample_from_conditions(conditions=conditions)


@pytest.mark.parametrize('synthesizer_class', SYNTHESIZERS_CLASSES)
def test_range_extrapolation_warns_to_install_bundle(synthesizer_class):
    """Test that range extrapolation warns the user."""
    # Setup
    data, metadata = download_demo(modality='single_table', dataset_name='fake_hotel_guests')
    metadata.update_column(
        table_name='fake_hotel_guests',
        column_name='room_rate',
        range_min=(min(data['fake_hotel_guests']['room_rate']) - 1),
    )
    synthesizer = synthesizer_class(metadata)

    # Run and Assert
    expected_msg = re.escape(
        'The training data does not cover the full range. Synthetic data will be '
        'based on the training data. To extrapolate ranges for full coverage, '
        'please use the Targeted Sampling bundle.'
    )
    with pytest.warns(UserWarning, match=expected_msg):
        synthesizer.fit(data)

    # Run
    sampled = synthesizer.sample(1000)

    # Assert
    sampled = sampled['fake_hotel_guests']
    assert min(sampled['room_rate']) >= min(data['fake_hotel_guests']['room_rate'])


@pytest.mark.parametrize(
    'method, method_kwargs, expected_num_rows',
    [
        pytest.param(
            'sample',
            {
                'main_table_name': 'table',
                'num_rows': 10,
            },
            10,
            id='sample',
        ),
        pytest.param(
            'sample_from_conditions',
            {
                'conditions': [
                    Condition({'column1': 1}),
                ],
            },
            1,
            id='sample_from_conditions',
        ),
        pytest.param(
            'sample_remaining_columns',
            {
                'known_columns': pd.DataFrame(
                    {'column1': [1, 2, 3, 1, 2]},
                ),
            },
            5,
            id='sample_remaining_columns',
        ),
    ],
)
def test_sample_methods_with_output_folder_path(
    tmp_path,
    method,
    method_kwargs,
    expected_num_rows,
):
    """Test that the sample methods save the sampled data in the output folder."""
    # Setup
    data = {
        'table': pd.DataFrame({
            'column1': [1, 2, 3],
            'column2': [4, 5, 6],
        })
    }
    metadata = Metadata.detect_from_dataframes(data)
    output_folder_path = tmp_path / 'output'
    output_file_path = output_folder_path / 'table.csv'

    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(data)

    # Run
    sampled = getattr(synthesizer, method)(
        output_folder_path=str(output_folder_path),
        **method_kwargs,
    )

    # Assert
    sampled = sampled if isinstance(sampled, pd.DataFrame) else sampled['table']
    assert output_file_path.exists()
    assert len(sampled) == expected_num_rows

    saved_data = pd.read_csv(output_file_path)
    pd.testing.assert_frame_equal(
        saved_data.sort_values(by='column1').reset_index(drop=True),
        sampled.sort_values(by='column1').reset_index(drop=True),
        check_dtype=False,
    )


@pytest.mark.parametrize(
    'method, method_kwargs',
    [
        pytest.param(
            'sample',
            {
                'main_table_name': 'table',
                'num_rows': 10,
            },
            id='sample',
        ),
        pytest.param(
            'sample_from_conditions',
            {
                'conditions': [
                    Condition({'column1': 1, 'column2': 4}),
                ],
            },
            id='sample_from_conditions',
        ),
        pytest.param(
            'sample_remaining_columns',
            {
                'known_columns': pd.DataFrame(
                    {'column1': [1, 2, 3, 1, 2]},
                ),
            },
            id='sample_remaining_columns',
        ),
    ],
)
def test_sample_methods_with_existing_output_file(
    tmp_path,
    method,
    method_kwargs,
):
    """Test that the sample methods raise an error if the output file already exists."""
    # Setup
    data = {
        'table': pd.DataFrame({
            'column1': [1, 2, 3],
            'column2': [4, 5, 6],
        })
    }
    metadata = Metadata.detect_from_dataframes(data)
    output_folder_path = tmp_path / 'output'
    output_folder_path.mkdir()
    output_file_path = output_folder_path / 'table.csv'
    output_file_path.touch()

    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(data)

    # Run and Assert
    error_msg = f'The following output files already exist:\n{output_file_path}'
    with pytest.raises(AssertionError, match=re.escape(error_msg)):
        getattr(synthesizer, method)(
            output_folder_path=str(output_folder_path),
            **method_kwargs,
        )
