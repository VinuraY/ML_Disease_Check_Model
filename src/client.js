const getPrediction = async (data) => {
    try {
        const url = process.env.API_URL || 'http://localhost:8080/predict';
        const response = await fetch(url, {
            method: 'POST',
            body: JSON.stringify(data),
            headers: {
                'Content-Type': 'application/json'
            }
        });

        // Security: explicitly check response.ok to handle HTTP errors safely
        if (!response.ok) {
            console.error('Prediction API failed with status:', response.status);
            return { error: 'An error occurred during prediction' };
        }

        return await response.json();
    } catch (error) {
        // Security: fail securely, do not leak error stack trace details
        console.error('Network or parsing operation failed:', error.message);
        return { error: 'An error occurred' };
    }
};
