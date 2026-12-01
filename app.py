"""
Verinews-X: AI-Powered Fake News Detection and Verification System
Backend Server (app.py)

Flask application providing:
- Web dashboard serving (templates/index.html)
- Static assets serving (CSS, JS)
- REST API for news credibility verification (/api/predict)
- REST API for audit history logging (/api/history)
- Centralized error handling and health checks
"""

import os
import sys
import datetime
import logging
from flask import Flask, render_template, request, jsonify, make_response
from email.message import EmailMessage
import smtplib
from flask import redirect, request

MAIL_USERNAME = "nandininganure2005@gmail.com"
MAIL_PASSWORD = "nandiharshishrav"
MAIL_TO = "nandininganure2005@gmail.com"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('verinews.app')

# Initialize Flask Application
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static')
)

@app.route("/send-feedback", methods=["POST"])
def send_feedback():
  name = request.form.get("name", "").strip()
  email = request.form.get("email", "").strip()
  message = request.form.get("message", "").strip()

  if not name or not email or not message:
    return redirect("/#contact")
    msg = EmailMessage()
  msg["Subject"] = f"Verinews-X Feedback from {name}"
  msg["From"] = MAIL_USERNAME
  msg["To"] = MAIL_TO
  msg["Reply-To"] = email
  msg.set_content(f"Name: {name}\nEmail: {email}\n\nMessage:\n{message}")

  with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
    server.login(MAIL_USERNAME, MAIL_PASSWORD)
    server.send_message(msg)

  return redirect("/#contact")

# Application Configuration
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'verinews-x-college-project-2026-secret')
app.config['JSON_SORT_KEYS'] = False
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024  # 2MB max request payload


# ============================================================================
# Core Page Routes
# ============================================================================

@app.route('/')
@app.route('/verifier')
def index():
    """
    Renders the Verinews-X verification dashboard homepage.
    """
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health_check():
    """
    System health check endpoint for monitoring service availability.
    """
    return jsonify({
        'status': 'healthy',
        'service': 'Verinews-X Backend',
        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'python_version': sys.version.split()[0]
    }), 200


# ============================================================================
# API Endpoints
# ============================================================================

@app.route('/api/predict', methods=['POST'])
def predict_news():
    """
    Analyzes submitted news headline/text using NLP and ML model.
    Expects JSON: { "title": "optional", "text": "required" }
    """
    try:
        # Parse payload (accepts JSON or Form data)
        if request.is_json:
            data = request.get_json(silent=True) or {}
        else:
            data = request.form.to_dict()

        news_text = (data.get('text') or '').strip()
        news_title = (data.get('title') or '').strip()

        # Input Validation
        if not news_text:
            return jsonify({
                'status': 'error',
                'error': 'Article content is required. Please paste news body or headline to analyze.'
            }), 400

        if len(news_text) < 25:
            return jsonify({
                'status': 'error',
                'error': 'Text is too short for reliable feature extraction. Please enter at least 25 characters.'
            }), 400

        if len(news_text) > 30000:
            return jsonify({
                'status': 'error',
                'error': 'Text exceeds maximum allowable length of 30,000 characters.'
            }), 400

        # Attempt to invoke ML prediction service
        try:
            from ml.predict import predict_article
            result = predict_article(text=news_text, title=news_title)
        except FileNotFoundError as fnf_err:
            logger.warning(f"Model artifacts missing on disk: {fnf_err}")
            return jsonify({
                'status': 'error',
                'error': "Model artifacts not yet found. Please run 'python -m ml.train' to generate trained artifacts."
            }), 503
        except ValueError as val_err:
            return jsonify({
                'status': 'error',
                'error': str(val_err)
            }), 400
        except Exception as ml_err:
            logger.error(f"Inference error: {ml_err}", exc_info=True)
            return jsonify({
                'status': 'error',
                'error': f"Inference engine failure: {str(ml_err)}"
            }), 500

        # Save to SQLite History
        try:
            from database.db import save_analysis
            save_analysis(
                title=news_title,
                text=news_text,
                prediction=result.get('prediction', 'UNKNOWN'),
                trust_score=result.get('trust_score', 0.0),
                prob_real=result.get('probabilities', {}).get('real', 0.0),
                prob_fake=result.get('probabilities', {}).get('fake', 0.0)
            )
        except Exception as db_err:
            logger.warning(f"Could not persist analysis to SQLite: {db_err}")

        return jsonify(result), 200

    except Exception as e:
        logger.error(f"Unhandled error in /api/predict: {e}", exc_info=True)
        return jsonify({
            'status': 'error',
            'error': f'Internal server error while processing verification: {str(e)}'
        }), 500


@app.route('/api/history', methods=['GET', 'DELETE'])
def manage_history():
    """
    GET: Retrieves recent analysis history from SQLite.
    DELETE: Clears all logged analysis records.
    """
    try:
        from database.db import get_recent_analyses, clear_all_history

        if request.method == 'GET':
            limit = request.args.get('limit', default=15, type=int)
            records = get_recent_analyses(limit=limit)
            return jsonify({
                'status': 'success',
                'count': len(records),
                'history': records
            }), 200

        elif request.method == 'DELETE':
            clear_all_history()
            return jsonify({
                'status': 'success',
                'message': 'Analysis history cleared successfully.'
            }), 200

    except ImportError:
        # Graceful response before database implementation
        if request.method == 'GET':
            return jsonify({
                'status': 'success',
                'count': 0,
                'history': [],
                'notice': 'Database module pending initialization.'
            }), 200
        else:
            return jsonify({
                'status': 'success',
                'message': 'History cleared (database not yet linked).'
            }), 200
    except Exception as e:
        logger.error(f"History operation error: {e}", exc_info=True)
        return jsonify({
            'status': 'error',
            'error': f'Database operation failed: {str(e)}'
        }), 500


# ============================================================================
# Centralized Error Handlers
# ============================================================================

@app.errorhandler(400)
def bad_request_error(error):
    if request.path.startswith('/api/'):
        return jsonify({'status': 'error', 'error': 'Bad Request', 'message': str(error)}), 400
    return render_template('index.html'), 400


@app.errorhandler(404)
def not_found_error(error):
    if request.path.startswith('/api/'):
        return jsonify({'status': 'error', 'error': 'Endpoint Not Found'}), 404
    # For HTML requests, redirect back to index
    return render_template('index.html'), 404


@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({
        'status': 'error',
        'error': 'Payload Too Large. Article submission exceeds the 2MB size limit.'
    }), 413


@app.errorhandler(500)
def internal_server_error(error):
    logger.error(f"Internal server error: {error}", exc_info=True)
    if request.path.startswith('/api/'):
        return jsonify({'status': 'error', 'error': 'Internal Server Error'}), 500
    return render_template('index.html'), 500


# ============================================================================
# Application Entry Point
# ============================================================================

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    host = os.environ.get('HOST', '127.0.0.1')
    debug = os.environ.get('FLASK_DEBUG', 'True').lower() in ('true', '1', 'yes')

    print("=" * 65)
    print("  VERINEWS-X: AI-Powered Fake News Detection & Verification")
    print(f"  Local Development Server: http://{host}:{port}")
    print(f"  Debug Mode: {'Enabled' if debug else 'Disabled'}")
    print("=" * 65)

    app.run(host=host, port=port, debug=debug)

