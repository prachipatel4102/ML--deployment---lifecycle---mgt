from app import app


def run_tests():
    """Run Flask test_client checks for /health, /predict, and /predict_batch."""
    client = app.test_client()

    # 1. Health check
    resp_health = client.get('/health')
    assert resp_health.status_code == 200, f'Expected 200, got {resp_health.status_code}'
    health_json = resp_health.get_json()
    assert health_json == {'status': 'ok', 'model_version': 'v1'}, health_json
    print('GET /health:', resp_health.status_code, health_json)

    # 2. Valid /predict request with exact input: 4, 32000, 150, 1, 2
    valid_payload = {
        'age_years': 4,
        'km_driven': 32000,
        'engine_cc': 150,
        'owner_count': 1,
        'brand_tier': 2,
    }
    resp_valid = client.post('/predict', json=valid_payload)
    print('POST /predict (valid):', resp_valid.status_code, resp_valid.get_json())
    assert resp_valid.status_code == 200
    valid_json = resp_valid.get_json()
    assert 'predicted_price_inr' in valid_json and valid_json['model_version'] == 'v1'

    # 3. Bad-input tests for /predict (each must return 400)
    missing_field_payload = {
        'age_years': 4,
        'km_driven': 32000,
        'engine_cc': 150,
        'owner_count': 1,
    }
    resp_missing = client.post('/predict', json=missing_field_payload)
    print('POST /predict (missing field):', resp_missing.status_code, resp_missing.get_json())
    assert resp_missing.status_code == 400

    non_numeric_payload = {
        'age_years': 4,
        'km_driven': 'thirty two thousand',
        'engine_cc': 150,
        'owner_count': 1,
        'brand_tier': 2,
    }
    resp_non_num = client.post('/predict', json=non_numeric_payload)
    print('POST /predict (non-numeric):', resp_non_num.status_code, resp_non_num.get_json())
    assert resp_non_num.status_code == 400

    bad_age_payload = {
        'age_years': 35,
        'km_driven': 32000,
        'engine_cc': 150,
        'owner_count': 1,
        'brand_tier': 2,
    }
    resp_bad_age = client.post('/predict', json=bad_age_payload)
    print('POST /predict (age_years > 30):', resp_bad_age.status_code, resp_bad_age.get_json())
    assert resp_bad_age.status_code == 400

    neg_km_payload = {
        'age_years': 4,
        'km_driven': -500,
        'engine_cc': 150,
        'owner_count': 1,
        'brand_tier': 2,
    }
    resp_neg_km = client.post('/predict', json=neg_km_payload)
    print('POST /predict (negative km_driven):', resp_neg_km.status_code, resp_neg_km.get_json())
    assert resp_neg_km.status_code == 400

    resp_not_json = client.post('/predict', data='age_years=4&km_driven=32000', content_type='text/plain')
    print('POST /predict (non-JSON body):', resp_not_json.status_code, resp_not_json.get_json())
    assert resp_not_json.status_code == 400

    # 4. /predict_batch for 3 listings vs 3 separate /predict calls
    three_listings = [
        valid_payload,
        {'age_years': 2, 'km_driven': 11500, 'engine_cc': 125, 'owner_count': 1, 'brand_tier': 2},
        {'age_years': 8, 'km_driven': 55000, 'engine_cc': 350, 'owner_count': 2, 'brand_tier': 3},
    ]
    individual_preds = []
    for item in three_listings:
        r = client.post('/predict', json=item)
        assert r.status_code == 200
        individual_preds.append(r.get_json()['predicted_price_inr'])

    resp_batch = client.post('/predict_batch', json=three_listings)
    print('POST /predict_batch (3 listings):', resp_batch.status_code, resp_batch.get_json())
    assert resp_batch.status_code == 200
    batch_preds = resp_batch.get_json()['predictions']
    assert batch_preds == individual_preds, f'{batch_preds} != {individual_preds}'
    print('Batch equals 3 separate /predict calls:', batch_preds)

    # 5. /predict_batch bad-input checks (empty list & > 100 items)
    resp_empty = client.post('/predict_batch', json=[])
    print('POST /predict_batch (empty list):', resp_empty.status_code, resp_empty.get_json())
    assert resp_empty.status_code == 400

    resp_over_limit = client.post('/predict_batch', json=[valid_payload] * 101)
    print('POST /predict_batch (> 100 items):', resp_over_limit.status_code, resp_over_limit.get_json())
    assert resp_over_limit.status_code == 400

    print('All Flask API tests passed!')


if __name__ == '__main__':
    run_tests()
